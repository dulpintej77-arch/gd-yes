// Auto-play for Geometry Dash 2.2091 / Geode 6.
// Supports the normal cube + ship routes in Stereo Madness, Back On Track,
// and Polargeist (including yellow jump-orb decisions).
//
// Notes:
// - This is a heuristic simulator, not a byte-for-byte copy of GD physics.
// - Yellow orbs are modeled as press-edge actions while the player is touching
//   the orb. A held button before contact does not count as an orb tap.
// - Learning is intended for Normal mode with Auto-Retry enabled.

#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace geode::prelude;

// ===================== PLANNER =====================
enum BotKind {
    KindSolid,
    KindHazard,
    KindShip,
    KindCube,
    KindPadYellow,
    KindPadPink,
    KindPadRed,
    KindOrb
};

enum BotStyle { StyleLate, StyleEarly, StyleRandom };

struct BotBox {
    float x0, x1, y0, y1;
    int kind;
};

// Physics values are measured and gently corrected while the level runs.
// The game runs its normal physics at 240 steps/second.
struct BotPhysics {
    float vx = 1.29825f;
    float k = 0.225f;
    float g = 0.2157f;
    float v0 = 11.18f;
};

struct BotState {
    float y = 105.f;
    float vy = 0.f;
    float floor = 90.f;
    float ceil = 100000.f;
    bool ground = true;
    bool ship = false;
    int pad = -1;
    int lastOrb = -1;
};

struct BotPlan {
    std::vector<char> hold;
    std::vector<BotState> state;
    float x0 = 0.f;
    float vx = 1.29825f;
};

static void botShipBand(BotState& s, float portalY) {
    s.floor = std::max(90.f, std::floor((portalY - 150.f) / 30.f) * 30.f);
    s.ceil = s.floor + 300.f;
}

static float botPadSpeed(int kind, bool ship) {
    if (kind == KindPadPink) return ship ? 5.6f : 10.4f;
    if (kind == KindPadRed) return ship ? 10.08f : 20.f;
    return 16.f;
}

struct BotPlanner {
    static constexpr int HORIZON = 288;
    static constexpr int SHIP_STEP = 3;
    static constexpr size_t TABLE = 1 << 15;

    std::vector<BotBox> boxes;
    std::vector<std::vector<int>> columns;
    BotPhysics phys;
    std::vector<float> deaths;
    std::mt19937 rng{std::random_device{}()};

    struct Node {
        BotState s;
        char option[2];
        char count;
        char next;
        bool prev;
    };

    std::vector<Node> stack;

    struct Slot {
        uint64_t key = 0;
        uint32_t stamp = 0;
    };

    std::vector<Slot> table = std::vector<Slot>(TABLE);
    uint32_t stamp = 0;
    size_t used = 0;

    static int column(float x) {
        return std::max(0, static_cast<int>(x / 30.f));
    }

    void setBoxes(std::vector<BotBox> list) {
        boxes = std::move(list);
        std::sort(boxes.begin(), boxes.end(),
            [](BotBox const& a, BotBox const& b) { return a.x0 < b.x0; });

        columns.clear();
        for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
            int first = column(boxes[i].x0 - 45.f);
            int last = column(boxes[i].x1 + 45.f);
            if (last >= static_cast<int>(columns.size()))
                columns.resize(static_cast<size_t>(last + 1));
            for (int c = first; c <= last; ++c)
                columns[static_cast<size_t>(c)].push_back(i);
        }
    }

    std::vector<int> const& near(float x) const {
        static std::vector<int> const none;
        int c = column(x);
        return c < static_cast<int>(columns.size())
            ? columns[static_cast<size_t>(c)] : none;
    }

    // Returns the index of an un-used orb whose hitbox currently overlaps the
    // simulated cube. Object rectangles are the game's object hitbox bounds;
    // the player is approximated by a 30x30 square.
    int touchingOrbIndex(BotState const& s, float x) const {
        if (s.ship) return -1;
        constexpr float half = 15.f;
        for (int i : near(x)) {
            BotBox const& b = boxes[static_cast<size_t>(i)];
            if (b.kind != KindOrb || i == s.lastOrb) continue;
            if (x + half < b.x0 || x - half > b.x1) continue;
            if (s.y + half < b.y0 || s.y - half > b.y1) continue;
            return i;
        }
        return -1;
    }

    // Gives the search a second input branch when a yellow orb is close enough
    // that a press/release decision may soon be required.
    bool orbOpportunity(BotState const& s, float x) const {
        if (s.ship) return false;
        constexpr float half = 15.f;
        constexpr int look = 10;

        for (int step = 0; step <= look; ++step) {
            float f = static_cast<float>(step);
            float px = x + phys.vx * f;
            float py = s.y + phys.k * (
                f * s.vy - phys.g * f * (f + 1.f) * 0.5f
            );

            for (int i : near(px)) {
                BotBox const& b = boxes[static_cast<size_t>(i)];
                if (b.kind != KindOrb || i == s.lastOrb) continue;

                // A small early margin lets the search release a held input
                // and create a fresh press during the actual contact window.
                bool horizontal =
                    px + half + 12.f >= b.x0 &&
                    px - half - 12.f <= b.x1;
                bool vertical =
                    py + half + 24.f >= b.y0 &&
                    py - half - 24.f <= b.y1;
                if (horizontal && vertical) return true;
            }
        }
        return false;
    }

    // Advance one physics step. `prevHold` is the button state from the
    // previous step, so an orb only activates on a new press edge.
    bool move(BotState& s, float x, bool hold, bool prevHold, float margin) const {
        constexpr float half = 15.f;
        bool orbActivated = false;

        if (!s.ship && hold && !prevHold) {
            int orb = touchingOrbIndex(s, x);
            if (orb >= 0) {
                // Yellow orb = normal cube jump velocity.
                s.vy = phys.v0;
                s.ground = false;
                s.lastOrb = orb;
                orbActivated = true;
            }
        }

        if (!s.ship) {
            if (!orbActivated && s.ground && hold)
                s.vy = phys.v0;
            s.vy = std::max(s.vy - phys.g, -15.f);
        } else {
            bool falling = s.vy < 1.916f;
            float mult = hold ? -1.f : (falling ? 0.8f : 1.2f);
            float extra = hold && falling ? 0.5f : 0.4f;
            s.vy = std::clamp(s.vy - phys.g * mult * extra, -6.4f, 8.f);
        }

        s.y += s.vy * phys.k;
        s.ground = false;

        if (s.y - half <= s.floor && s.vy <= 0.f) {
            s.y = s.floor + half;
            s.vy = 0.f;
            s.ground = true;
        }

        if (s.ship && s.y + half >= s.ceil) {
            s.y = s.ceil - half;
            s.vy = std::min(s.vy, 0.f);
        }

        float const snap = std::clamp(10.f - margin, 6.f, 10.f);
        float const inner = 4.5f + margin * 0.5f;
        float const wide = half + margin;
        auto const& list = near(x);

        // Pads, portals and blocks. Orbs are intentionally excluded here:
        // they are input-triggered, not solid objects or automatic pads.
        for (int i : list) {
            BotBox const& b = boxes[static_cast<size_t>(i)];
            if (b.kind == KindHazard || b.kind == KindOrb ||
                b.x1 <= x - half || b.x0 >= x + half)
                continue;

            float bottom = s.y - half;
            float top = s.y + half;
            if (top <= b.y0 || bottom >= b.y1) continue;

            if (b.kind >= KindPadYellow && b.kind <= KindPadRed) {
                if (s.pad != i) {
                    s.pad = i;
                    s.vy = botPadSpeed(b.kind, s.ship);
                    s.ground = false;
                }
            } else if (b.kind == KindShip) {
                if (!s.ship) {
                    s.ship = true;
                    s.vy *= 0.5f;
                    botShipBand(s, (b.y0 + b.y1) / 2.f);
                }
            } else if (b.kind == KindCube) {
                if (s.ship) {
                    s.ship = false;
                    s.vy *= 0.5f;
                    s.floor = 90.f;
                    s.ceil = 100000.f;
                }
            } else if (s.vy <= 0.f && bottom >= b.y1 - snap) {
                s.y = b.y1 + half;
                s.vy = 0.f;
                s.ground = true;
            } else if (s.ship && s.vy >= 0.f && top <= b.y0 + snap) {
                s.y = b.y0 - half;
                s.vy = 0.f;
            } else if (x + inner > b.x0 && x - inner < b.x1 &&
                       s.y + inner > b.y0 && s.y - inner < b.y1) {
                return false;
            }
        }

        // Spikes and other hazards use a conservative expanded hitbox.
        for (int i : list) {
            BotBox const& b = boxes[static_cast<size_t>(i)];
            if (b.kind != KindHazard ||
                b.x1 <= x - wide || b.x0 >= x + wide)
                continue;
            if (s.y + wide > b.y0 && s.y - wide < b.y1)
                return false;
        }

        return true;
    }

    float marginAt(float x, float base) const {
        for (float d : deaths) {
            if (x > d - 100.f && x < d + 30.f)
                return base + 2.f;
        }
        return base;
    }

    float gapTarget(BotState const& s, float x) const {
        std::pair<float, float> walls[48];
        int count = 0;

        for (float probe : {x + 20.f, x + 70.f}) {
            for (int i : near(probe)) {
                BotBox const& b = boxes[static_cast<size_t>(i)];
                if (b.kind > KindHazard || b.x1 <= x - 15.f ||
                    b.x0 >= x + 100.f)
                    continue;
                if (count < 48)
                    walls[count++] = {b.y0 - 18.f, b.y1 + 18.f};
            }
        }

        std::sort(walls, walls + count);
        float best = s.y;
        float bestCost = 1e9f;
        float cursor = s.floor + 15.f;
        float top = std::min(s.ceil, s.floor + 300.f) - 15.f;

        auto consider = [&](float lo, float hi) {
            if (hi < lo) return;
            float room = std::min(30.f, (hi - lo) / 2.f);
            float target = std::clamp(s.y, lo + room, hi - room);
            float cost = std::abs(target - s.y) -
                         std::min(hi - lo, 120.f) * 0.5f;
            if (cost < bestCost) {
                bestCost = cost;
                best = target;
            }
        };

        for (int n = 0; n < count; ++n) {
            consider(cursor, std::min(walls[n].first, top));
            cursor = std::max(cursor, walls[n].second);
        }
        consider(cursor, top);
        return best;
    }

    void forgetDead() {
        ++stamp;
        used = 0;
        if (stamp == 0) {
            for (auto& slot : table) slot.stamp = 0;
            stamp = 1;
        }
    }

    static uint64_t key(int depth, BotState const& s, bool prev) {
        auto q = [](float v) {
            return static_cast<uint64_t>(std::lround(v) + 32768) & 0xFFFF;
        };

        float ys = s.ship ? 0.5f : 4.f;
        float vs = s.ship ? 2.f : 20.f;
        uint64_t k =
            (static_cast<uint64_t>(depth) << 40) |
            (q(s.y * ys) << 20) |
            (q(s.vy * vs) << 4) |
            (prev ? 8u : 0u) |
            (s.ship && prev ? 4u : 0u) |
            (s.ground ? 2u : 0u) |
            (s.ship ? 1u : 0u);

        // The most recently used pad/orb changes future transitions. Mix both
        // into the memo key so a state with a different orb history is distinct.
        k ^= static_cast<uint64_t>(static_cast<uint32_t>(s.pad + 1)) *
             0x9E3779B97F4A7C15ull;
        k ^= static_cast<uint64_t>(static_cast<uint32_t>(s.lastOrb + 1)) *
             0xD6E8FEB86659FD93ull;
        return k;
    }

    static size_t slotOf(uint64_t k) {
        return static_cast<size_t>((k * 0x9E3779B97F4A7C15ull) >> 49);
    }

    bool isDead(uint64_t k) const {
        for (size_t i = slotOf(k);; i = (i + 1) & (TABLE - 1)) {
            if (table[i].stamp != stamp) return false;
            if (table[i].key == k) return true;
        }
    }

    void markDead(uint64_t k) {
        if (used >= TABLE / 2) return;
        size_t i = slotOf(k);
        while (table[i].stamp == stamp) {
            if (table[i].key == k) return;
            i = (i + 1) & (TABLE - 1);
        }
        table[i].key = k;
        table[i].stamp = stamp;
        ++used;
    }

    void push(BotState const& s, bool prev, int from,
              float x0, int style) {
        int depth = from + static_cast<int>(stack.size()) - 1;
        Node n{s, {0, 1}, 1, 0, prev};

        if (s.ship) {
            if (stack.empty() || depth % SHIP_STEP == 0) {
                bool up;
                if (style == StyleRandom) {
                    up = (rng() & 1u) == 0;
                } else {
                    float target = gapTarget(s, x0 + phys.vx * depth) +
                                   (style == StyleEarly ? 20.f : 0.f);
                    up = s.y + s.vy * phys.k * 14.f < target;
                }
                n.option[0] = static_cast<char>(up);
                n.option[1] = static_cast<char>(!up);
                n.count = 2;
            } else {
                n.option[0] = static_cast<char>(prev);
            }
        } else if (s.ground) {
            bool jumpFirst = style == StyleEarly ||
                (style == StyleRandom && (rng() & 1u) == 0);
            n.option[0] = static_cast<char>(jumpFirst);
            n.option[1] = static_cast<char>(!jumpFirst);
            n.count = 2;
        } else if (orbOpportunity(s, x0 + phys.vx * depth)) {
            // In air near an orb, branch between keeping the current state and
            // flipping it. This allows a real press edge at the orb window.
            n.option[0] = static_cast<char>(prev);
            n.option[1] = static_cast<char>(!prev);
            n.count = 2;
        } else {
            n.option[0] = static_cast<char>(prev);
        }

        stack.push_back(n);
    }

    void copyPath(BotPlan& out) const {
        out.hold.clear();
        out.state.clear();
        for (size_t i = 0; i + 1 < stack.size(); ++i) {
            out.hold.push_back(stack[i].option[stack[i].next - 1]);
            out.state.push_back(stack[i].s);
        }
    }

    bool search(float x0, BotState const& start, bool startHold,
                int from, int style, float margin, int budget,
                BotPlan& out) {
        stack.clear();
        out.hold.clear();
        out.state.clear();
        push(start, startHold, from, x0, style);

        size_t deepest = 1;
        bool unsaved = false;

        while (!stack.empty() && budget > 0) {
            int depth = from + static_cast<int>(stack.size()) - 1;
            if (depth >= HORIZON) {
                copyPath(out);
                return true;
            }

            Node& n = stack.back();
            if (n.next >= n.count) {
                if (unsaved && stack.size() == deepest) {
                    copyPath(out);
                    unsaved = false;
                }
                markDead(key(depth, n.s, n.prev));
                stack.pop_back();
                continue;
            }

            bool hold = n.option[static_cast<int>(n.next++)];
            bool prev = n.prev;
            BotState s = n.s;
            float x = x0 + phys.vx * (depth + 1);
            --budget;

            if (!move(s, x, hold, prev, marginAt(x, margin)))
                continue;
            if (isDead(key(depth + 1, s, hold)))
                continue;

            push(s, hold, from, x0, style);
            if (stack.size() > deepest) {
                deepest = stack.size();
                unsaved = true;
            }
        }

        if (unsaved) copyPath(out);
        return false;
    }

    void centerJump(float x0, BotPlan& plan, float margin) {
        int size = static_cast<int>(plan.hold.size());
        int j = 0;
        while (j < size && !plan.hold[static_cast<size_t>(j)]) ++j;
        if (j >= size || plan.state[static_cast<size_t>(j)].ship) return;

        BotPlan tail;
        auto jumpAt = [&](int t) {
            BotState s = plan.state[static_cast<size_t>(t)];
            float x = x0 + phys.vx * (t + 1);
            bool prev = t > 0 ? plan.hold[static_cast<size_t>(t - 1)] != 0 : false;
            return s.ground && move(s, x, true, prev, marginAt(x, margin)) &&
                   search(x0, s, true, t + 1, StyleLate, margin, 1500, tail);
        };

        int early = j;
        while (early >= 4 && early > j - 40 && jumpAt(early - 4))
            early -= 4;
        int mid = (early + j) / 2;
        if (mid == j || !jumpAt(mid)) return;

        plan.hold.resize(static_cast<size_t>(mid));
        plan.hold.push_back(1);
        plan.hold.insert(plan.hold.end(), tail.hold.begin(), tail.hold.end());
        plan.state.resize(static_cast<size_t>(mid + 1));
        plan.state.insert(plan.state.end(), tail.state.begin(), tail.state.end());
    }

    BotPlan make(float x0, BotState const& start, bool holding, int style) {
        BotPlan best;
        for (float margin : {3.f, 0.f, -2.f}) {
            forgetDead();
            BotPlan plan;
            int budget = start.ship ? 12000 : 7000;
            if (search(x0, start, holding, 0, style, margin, budget, plan)) {
                if (style == StyleLate && !start.ship)
                    centerJump(x0, plan, margin);
                best = std::move(plan);
                break;
            }
            if (plan.hold.size() > best.hold.size())
                best = std::move(plan);
        }

        best.x0 = x0;
        best.vx = phys.vx;
        return best;
    }
};

// ===================== LEARNER =====================
struct BotLearner {
    std::vector<int> best;
    std::vector<int> run;
    int bestTick = 0;
    int fails = 0;
    int tries = 0;
    int unit = 1;
    float bestPercent = 0.f;
    bool solved = false;
    bool held = false;
    int cut = 0;
    int styleEnd = 0;
    int style = StyleLate;

    static bool heldAt(std::vector<int> const& flips, int tick) {
        auto n = std::upper_bound(flips.begin(), flips.end(), tick) - flips.begin();
        return (n % 2) == 1;
    }

    template <class Guess>
    bool step(int tick, Guess&& guess) {
        bool want = (solved || tick < cut) ? heldAt(best, tick) : guess();
        if (want != held) {
            run.push_back(tick);
            held = want;
        }
        return want;
    }

    int styleAt(int tick) const {
        return tick < styleEnd ? style : StyleLate;
    }

    void restart() {
        run.clear();
        held = false;
    }

    void finish(int tick) {
        ++tries;
        bool drifted = tick < cut - unit || (solved && tick < bestTick);
        if (drifted || tick > bestTick + 2 * unit) {
            best = run;
            bestTick = tick;
            solved = false;
            fails = 0;
        } else {
            ++fails;
        }
        plan();
        restart();
    }

    void win(int tick) {
        if (!solved) {
            best = run;
            bestTick = tick;
        }
        solved = true;
        plan();
    }

    void plan() {
        cut = styleEnd = 0;
        style = StyleLate;
        if (solved || bestTick <= 0) return;

        static int const back[] = {
            96, 160, 96, 160, 240, 240,
            384, 384, 576, 576, 864, 1200
        };
        cut = std::max(0, bestTick - back[fails % 12] * unit);
        if (fails > 0)
            style = fails % 3 == 1 ? StyleEarly : StyleRandom;
        styleEnd = bestTick + 60 * unit;
    }

    std::string save(std::vector<float> const& deaths) const {
        std::ostringstream out;
        out << bestTick << ' ' << solved << ' ' << tries << ' '
            << bestPercent << ' ' << deaths.size();
        for (float d : deaths)
            out << ' ' << static_cast<int>(d);
        for (int f : best)
            out << ' ' << f;
        return out.str();
    }

    void load(std::string const& text, std::vector<float>& deaths) {
        std::istringstream in(text);
        best.clear();
        deaths.clear();
        bestTick = fails = tries = 0;
        bestPercent = 0.f;
        solved = false;
        size_t count = 0;

        if (in >> bestTick >> solved >> tries >> bestPercent >> count) {
            for (size_t i = 0; i < count && i < 100; ++i) {
                int d = 0;
                if (in >> d)
                    deaths.push_back(static_cast<float>(d));
            }
            for (int f; in >> f;)
                best.push_back(f);
        }
        plan();
        restart();
    }
};

// ===================== GLOBAL STATE =====================
static BotPlanner g_planner;
static BotLearner g_learner;
static bool g_enabled = true;
static bool g_botInput = false;
static bool g_died = false;
static bool g_skipTry = false;

static std::string saveKey(GJGameLevel* level) {
    return "plan2-" + std::to_string(level->m_levelID.value());
}

static void setGameSpeed(float speed) {
    CCDirector::sharedDirector()->getScheduler()->setTimeScale(speed);
}

static int botKind(GameObject* o) {
    auto t = o->m_objectType;
    if (t == GameObjectType::Solid || t == GameObjectType::Slope)
        return KindSolid;
    if (t == GameObjectType::Hazard || t == GameObjectType::AnimatedHazard)
        return KindHazard;
    if (t == GameObjectType::GravityPad ||
        t == GameObjectType::InverseGravityPortal)
        return KindHazard;
    if (t == GameObjectType::ShipPortal)
        return KindShip;
    if (t == GameObjectType::CubePortal)
        return KindCube;
    if (t == GameObjectType::YellowJumpPad)
        return KindPadYellow;
    if (t == GameObjectType::PinkJumpPad)
        return KindPadPink;
    if (t == GameObjectType::RedJumpPad)
        return KindPadRed;
    if (t == GameObjectType::YellowJumpRing)
        return KindOrb;
    return -1;
}

static bool isOrb(GameObject* o) {
    auto t = o->m_objectType;
    return t == GameObjectType::YellowJumpRing ||
           t == GameObjectType::PinkJumpRing ||
           t == GameObjectType::RedJumpRing ||
           t == GameObjectType::GravityRing ||
           t == GameObjectType::GreenRing;
}

// ===================== GAME LAYER HOOK =====================
class $modify(AutoBot, GJBaseGameLayer) {
public:
    struct Fields {
        BotPlan plan;
        int calls = 0;
        int lastPlanCall = -10;
        int madeCall = 0;
        int lastStep = -1;
        int wait = 12;
        int jumpHold = 0;
        std::vector<CCRect> orbs;
        int lastOrb = -1;       // planner's index into g_planner.boxes
        int lastRuleOrb = -1;   // separate index into the rule-mode orb list
        bool built = false;
        bool holding = false;
        bool practice = false;
        int lastTick = -1;
        int startTick = -1;
        int guessHold = 0;
        int cooldown = 0;
        int noise = 0;
        bool measured = false;
        bool lastAir = false;
        bool lastShip = false;
        float lastX = 0.f;
        float lastY = 0.f;
        float lastVy = 0.f;
    };

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) this->botTick();
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    void handleButton(bool down, int button, bool isPlayer1) {
        if (g_enabled && !g_botInput && button == 1 && PlayLayer::get())
            return;
        GJBaseGameLayer::handleButton(down, button, isPlayer1);
    }

    void botHold(bool down) {
        if (m_fields->holding == down) return;

        // Record which orb received this real press. The game itself still
        // handles ring activation through the ordinary handleButton path.
        if (down && !m_fields->holding && m_player1 && !m_player1->m_isShip) {
            float x = m_player1->getPositionX();
            float y = m_player1->getPositionY();
            CCRect playerRect(x - 15.f, y - 15.f, 30.f, 30.f);
            for (int i : g_planner.near(x)) {
                BotBox const& b = g_planner.boxes[static_cast<size_t>(i)];
                if (b.kind != KindOrb || i == m_fields->lastOrb) continue;
                CCRect orbRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
                if (playerRect.intersectsRect(orbRect)) {
                    m_fields->lastOrb = i;
                    break;
                }
            }
        }

        m_fields->holding = down;
        g_botInput = true;
        this->handleButton(down, 1, true);
        g_botInput = false;
    }

    void botTick() {
        auto pl = PlayLayer::get();
        if (!pl || static_cast<GJBaseGameLayer*>(pl) != this)
            return;

        auto p = m_player1;
        if (!g_enabled || !p) {
            setGameSpeed(1.f);
            this->botHold(false);
            g_skipTry = true;
            return;
        }

        if (p->m_isDead) g_died = true;
        if (g_died) return;

        // Use physics-step ticks, not integer level-percent ticks. Orb contact
        // windows are short; sampling only when the displayed percent changes
        // can miss the entire press window on some devices.
        int tick = ++m_fields->calls;
        m_fields->lastTick = tick;
        g_learner.unit = 1;

        bool practice = pl->m_isPracticeMode;
        m_fields->practice = practice;
        bool learning = !practice && !g_learner.solved;
        setGameSpeed(learning && tick < g_learner.cut ? 8.f : 1.f);

        if (!m_fields->built)
            this->botBuildWorld();
        this->botMeasure(p);

        auto guess = [&] { return this->botDecide(p, tick); };
        this->botHold(practice ? guess() : g_learner.step(tick, guess));
    }

    void botBuildWorld() {
        std::vector<BotBox> list;
        m_fields->orbs.clear();
        for (auto* o : CCArrayExt<GameObject*>(m_objects)) {
            if (!o) continue;
            if (isOrb(o))
                m_fields->orbs.push_back(o->getObjectRect());
            int kind = botKind(o);
            if (kind < 0) continue;
            CCRect r = o->getObjectRect();
            list.push_back({r.getMinX(), r.getMaxX(),
                            r.getMinY(), r.getMaxY(), kind});
        }
        g_planner.setBoxes(std::move(list));
        m_fields->built = true;
    }

    void botMeasure(PlayerObject* p) {
        float x = p->getPositionX();
        float y = p->getPositionY();
        float vy = static_cast<float>(p->m_yVelocity);
        bool air = !p->m_isOnGround;
        bool ship = p->m_isShip;
        BotPhysics& ph = g_planner.phys;

        if (m_fields->measured && !p->m_isUpsideDown &&
            p->m_vehicleSize == 1.f) {
            float dx = x - m_fields->lastX;
            if (dx > 0.8f && dx < 3.f)
                ph.vx = dx;

            if (air && m_fields->lastAir && ship == m_fields->lastShip &&
                std::abs(vy) > 4.f) {
                float k = (y - m_fields->lastY) / vy;
                if (k > 0.18f && k < 0.3f)
                    ph.k += 0.2f * (k - ph.k);
                float g = m_fields->lastVy - vy;
                if (!ship && g > 0.18f && g < 0.25f)
                    ph.g += 0.2f * (g - ph.g);
            }
        }

        m_fields->measured = true;
        m_fields->lastX = x;
        m_fields->lastY = y;
        m_fields->lastVy = vy;
        m_fields->lastAir = air;
        m_fields->lastShip = ship;
    }

    bool botDecide(PlayerObject* p, int tick) {
        int style = m_fields->practice ? StyleLate : g_learner.styleAt(tick);
        bool other = p->m_isUpsideDown || p->m_vehicleSize != 1.f ||
                     p->m_isBird || p->m_isDart || p->m_isSwing ||
                     p->m_isBall || p->m_isRobot || p->m_isSpider;
        return other ? this->botRules(p, style) : this->botFollow(p, style);
    }

    BotState botRealState(PlayerObject* p) {
        float x = p->getPositionX();
        BotState now;
        now.y = p->getPositionY();
        now.vy = static_cast<float>(p->m_yVelocity);
        now.ground = p->m_isOnGround;
        now.ship = p->m_isShip;
        now.lastOrb = m_fields->lastOrb;

        for (int i : g_planner.near(x)) {
            BotBox const& b = g_planner.boxes[static_cast<size_t>(i)];
            if (b.kind >= KindPadYellow && b.kind <= KindPadRed &&
                b.x1 > x - 15.f && b.x0 < x + 15.f &&
                b.y1 > now.y - 15.f && b.y0 < now.y + 15.f) {
                now.pad = i;
            }
        }
        return now;
    }

    static bool botOff(BotPlan const& plan, int i, BotState const& now) {
        float dy = 1e9f;
        float dv = 1e9f;
        for (int n = std::max(0, i - 1);
             n <= i + 1 && n < static_cast<int>(plan.state.size()); ++n) {
            dy = std::min(dy, std::abs(now.y - plan.state[static_cast<size_t>(n)].y));
            dv = std::min(dv, std::abs(now.vy - plan.state[static_cast<size_t>(n)].vy));
        }
        return dy > 2.f || dv > 1.5f;
    }

    bool botFollow(PlayerObject* p, int style) {
        float x = p->getPositionX();
        BotState now = this->botRealState(p);
        BotPlan& plan = m_fields->plan;
        int call = m_fields->calls;
        int size = static_cast<int>(plan.hold.size());
        int i = static_cast<int>(std::lround((x - plan.x0) / plan.vx));

        bool stale = call != m_fields->lastPlanCall + 1 || i < 0;
        int age = call - m_fields->madeCall;
        if (!stale) {
            if (i >= size) {
                stale = age >= 4;
            } else {
                bool modeChanged = plan.state[static_cast<size_t>(i)].ship != now.ship;
                bool orbChanged = plan.state[static_cast<size_t>(i)].lastOrb != now.lastOrb;
                bool off = botOff(plan, i, now) || orbChanged;
                bool jumpSoon = false;
                for (int n = i; n < i + 24 && n < size; ++n)
                    jumpSoon = jumpSoon || plan.hold[static_cast<size_t>(n)];
                bool lookFurther = i > BotPlanner::HORIZON / 3 &&
                                   (now.ship || !jumpSoon);
                bool urgent = modeChanged || (off && now.ground && !now.ship);
                stale = urgent ? age >= 4 :
                    (off || lookFurther) && age >= m_fields->wait;
            }
        }

        if (stale) {
            if (now.ship) {
                for (auto const& b : g_planner.boxes) {
                    if (b.x0 > x + 30.f) break;
                    if (b.kind == KindShip)
                        botShipBand(now, (b.y0 + b.y1) / 2.f);
                }
            }

            auto begin = std::chrono::steady_clock::now();
            plan = g_planner.make(x, now, m_fields->holding, style);
            float ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            m_fields->wait = std::clamp(static_cast<int>(ms * 10.f), 12, 60);
            m_fields->madeCall = call;
            m_fields->lastStep = -1;
            size = static_cast<int>(plan.hold.size());
            i = 0;
        }

        m_fields->lastPlanCall = call;
        bool want = false;

        if (i >= size) {
            want = now.ship && m_fields->holding;
        } else if (now.ship) {
            want = plan.hold[static_cast<size_t>(i)] != 0;
        } else {
            int first = std::clamp(m_fields->lastStep + 1, 0, i);
            for (int n = first; n <= i; ++n)
                want = want || plan.hold[static_cast<size_t>(n)] != 0;
        }

        m_fields->lastStep = i;
        if (now.ship) {
            m_fields->jumpHold = 0;
            return want;
        }

        // Do not stretch an orb tap into a multi-step jump hold. The planner
        // models the fresh press edge and the game handles the ring normally.
        bool orbTap = want && !m_fields->holding &&
                      g_planner.touchingOrbIndex(now, x) >= 0;
        if (orbTap) {
            m_fields->jumpHold = 0;
            return want;
        }

        if (want) m_fields->jumpHold = 4;
        if (m_fields->jumpHold > 0) {
            --m_fields->jumpHold;
            if (!now.ground && now.vy > 6.f)
                m_fields->jumpHold = 0;
            else
                want = true;
        }
        return want;
    }

    bool botRules(PlayerObject* p, int style) {
        if (m_fields->guessHold > 0) {
            --m_fields->guessHold;
            return true;
        }

        float x = p->getPositionX();
        float y = p->getPositionY();
        float half = 15.f * p->m_vehicleSize;
        float front = x + half;
        bool want = false;

        CCRect me(x - half, y - half, half * 2.f, half * 2.f);
        for (size_t i = 0; i < m_fields->orbs.size(); ++i) {
            if (static_cast<int>(i) == m_fields->lastRuleOrb) continue;
            if (!me.intersectsRect(m_fields->orbs[i])) continue;
            if (m_fields->holding) return false;
            m_fields->lastRuleOrb = static_cast<int>(i);
            return true;
        }

        if (p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing) {
            BotState s;
            s.y = y;
            s.floor = std::max(90.f, y - 150.f);
            s.ceil = s.floor + 300.f;
            float target = g_planner.gapTarget(s, x);
            float future = y + static_cast<float>(p->m_yVelocity) *
                           g_planner.phys.k * 24.f;
            bool flipped = p->m_isUpsideDown;

            if (p->m_isDart) {
                want = (y < target) != flipped;
            } else if (p->m_isShip) {
                want = (future < target) != flipped;
            } else if (!m_fields->holding && m_fields->cooldown == 0) {
                want = p->m_isSwing ? (future < target) != flipped
                     : flipped ? future > target + 8.f
                               : future < target - 8.f;
                if (want) m_fields->cooldown = 24;
            }
            if (m_fields->cooldown > 0) --m_fields->cooldown;
        } else if (p->m_isOnGround) {
            float dir = p->m_isUpsideDown ? -1.f : 1.f;
            float bottom = y * dir - half;
            for (float probe : {front + 10.f, front + 55.f}) {
                for (int i : g_planner.near(probe)) {
                    BotBox const& b = g_planner.boxes[static_cast<size_t>(i)];
                    if (b.x1 <= x - half || b.kind > KindHazard) continue;
                    float lo = dir > 0.f ? b.y0 : -b.y1;
                    float hi = dir > 0.f ? b.y1 : -b.y0;
                    if (hi <= bottom + 4.f ||
                        lo >= bottom + half * 2.f + 15.f)
                        continue;
                    float gap = b.x0 - front;
                    if (gap > -2.f && gap < 48.f) want = true;
                }
            }
            if (want && p->m_isRobot) m_fields->guessHold = 48;
        }

        if (style == StyleRandom) {
            if (m_fields->noise == 0 && g_planner.rng() % 90 == 0)
                m_fields->noise = 8;
            if (m_fields->noise > 0) {
                --m_fields->noise;
                want = !want;
            }
        }
        return want;
    }

    void botEndAttempt() {
        auto pl = PlayLayer::get();
        this->botHold(false);

        if (g_died && !g_skipTry && g_enabled && pl &&
            !pl->m_isPracticeMode && m_fields->lastTick > 0) {
            if (m_player1) {
                g_planner.deaths.push_back(m_player1->getPositionX());
                if (g_planner.deaths.size() > 30)
                    g_planner.deaths.erase(g_planner.deaths.begin());
            }
            g_learner.finish(m_fields->lastTick);
            Mod::get()->setSavedValue<std::string>(
                saveKey(pl->m_level), g_learner.save(g_planner.deaths));
        } else {
            g_learner.restart();
        }
        g_died = true;
    }

    void botStartAttempt() {
        g_died = false;
        g_skipTry = false;
        m_fields->plan.hold.clear();
        m_fields->plan.state.clear();
        m_fields->calls = 0;
        m_fields->lastPlanCall = -10;
        m_fields->lastStep = -1;
        m_fields->jumpHold = 0;
        m_fields->built = false;
        m_fields->measured = false;
        m_fields->lastOrb = -1;
        m_fields->lastRuleOrb = -1;
        m_fields->lastTick = -1;
        m_fields->startTick = -1;
        m_fields->guessHold = 0;
        m_fields->cooldown = 0;
        m_fields->noise = 0;
    }

    void botWin() {
        g_learner.win(m_fields->lastTick);
    }
};

// ===================== PLAY LAYER HOOK =====================
class $modify(AutoPlayLayer, PlayLayer) {
public:
    struct Fields {
        CCLabelBMFont* label = nullptr;
    };

    AutoBot* autoBot() {
        return static_cast<AutoBot*>(static_cast<GJBaseGameLayer*>(this));
    }

    bool init(GJGameLevel* level, bool dontCreateObjects) {
        g_enabled = Mod::get()->getSavedValue<bool>("enabled", true);
        g_learner.load(
            Mod::get()->getSavedValue<std::string>(saveKey(level), ""),
            g_planner.deaths
        );
        g_died = g_skipTry = false;
        return PlayLayer::init(level, dontCreateObjects);
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        if (g_died || !player || !player->m_isDead) return;
        g_died = true;
        if (g_enabled && !g_skipTry && !m_isPracticeMode)
            g_learner.bestPercent = std::max(
                g_learner.bestPercent, this->getCurrentPercent());
    }

    void resetLevel() {
        this->autoBot()->botEndAttempt();
        PlayLayer::resetLevel();
        this->autoBot()->botStartAttempt();
        this->botShowStatus();
    }

    void levelComplete() {
        if (g_enabled && !g_skipTry && !m_isPracticeMode) {
            g_learner.bestPercent = 100.f;
            this->autoBot()->botWin();
            Mod::get()->setSavedValue<std::string>(
                saveKey(m_level), g_learner.save(g_planner.deaths));
        }
        setGameSpeed(1.f);
        PlayLayer::levelComplete();
    }

    void onQuit() {
        setGameSpeed(1.f);
        PlayLayer::onQuit();
    }

    void botShowStatus() {
        if (!m_fields->label) {
            auto label = CCLabelBMFont::create("", "bigFont.fnt");
            label->setScale(0.35f);
            label->setAnchorPoint({0.f, 1.f});
            auto win = CCDirector::sharedDirector()->getWinSize();
            label->setPosition({8.f, win.height - 8.f});
            this->addChild(label, 1000);
            m_fields->label = label;
        }

        std::string text;
        if (g_enabled && g_learner.solved) {
            text = "Auto: solved";
        } else if (g_enabled) {
            text = "Auto: try " + std::to_string(g_learner.tries + 1) +
                   "  best " +
                   std::to_string(static_cast<int>(g_learner.bestPercent)) + "%";
        }
        m_fields->label->setString(text.c_str());
    }
};

// ===================== PAUSE MENU =====================
class $modify(AutoPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();
        setGameSpeed(1.f);

        auto win = CCDirector::sharedDirector()->getWinSize();
        auto menu = CCMenu::create();
        menu->setPosition({0.f, 0.f});
        this->addChild(menu, 100);

        auto addButton = [&](char const* text, float y, SEL_MenuHandler handler) {
            auto sprite = ButtonSprite::create(text);
            sprite->setScale(0.6f);
            auto button = CCMenuItemSpriteExtra::create(sprite, this, handler);
            button->setPosition({win.width - 60.f, y});
            menu->addChild(button);
        };

        addButton(g_enabled ? "Auto: ON" : "Auto: OFF", 25.f,
                  menu_selector(AutoPauseLayer::onToggleAuto));
        addButton("Clear path", 60.f,
                  menu_selector(AutoPauseLayer::onClearPath));
    }

    void onToggleAuto(CCObject* sender) {
        g_enabled = !g_enabled;
        g_skipTry = true;
        Mod::get()->setSavedValue<bool>("enabled", g_enabled);

        auto button = static_cast<CCMenuItemSpriteExtra*>(sender);
        auto sprite = static_cast<ButtonSprite*>(button->getNormalImage());
        sprite->setString(g_enabled ? "Auto: ON" : "Auto: OFF");
    }

    void onClearPath(CCObject*) {
        if (auto pl = PlayLayer::get()) {
            g_learner.load("", g_planner.deaths);
            g_skipTry = true;
            Mod::get()->setSavedValue<std::string>(
                saveKey(pl->m_level), "");
        }
    }
};
