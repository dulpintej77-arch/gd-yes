// Auto play for Geometry Dash 2.2091 (Geode 6).
// Cube, ship, ball, UFO and wave, with pads, orbs, gravity, mini and speed portals.
//
// 1) PLANNER: reads real hitboxes with non-negative spike margins, centers BOTH
//    ground jumps AND orb clicks in their safe window for maximum clearance,
//    prunes dead orb branches, and confirms orb clicks against GD velocity/gravity.
// 2) LEARNER: replays the known safe section, drops to 1x speed early, and keeps
//    using centered StyleLate planning instead of randomizing immediately.
// The green line in game is the path the bot means to take.
//
// Learning needs NORMAL mode with Auto-Retry ON.
#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace geode::prelude;

// ===================== PLANNER (plain C++) =====================
enum BotMode { ModeCube, ModeShip, ModeBall, ModeUfo, ModeWave };

enum BotKind {
    KindSolid, KindHazard,                                              // walls
    KindPadYellow, KindPadPink, KindPadRed, KindPadBlue,                // pads
    KindOrbYellow, KindOrbPink, KindOrbRed, KindOrbBlue, KindOrbGreen,  // orbs
    KindCube, KindShip, KindBall, KindUfo, KindWave,                    // mode portals
    KindInverse, KindNormal, KindBig, KindMini,                         // other portals
    KindSpeed0, KindSpeed1, KindSpeed2, KindSpeed3, KindSpeed4          // speed portals
};
enum BotStyle { StyleLate, StyleEarly, StyleRandom };

static bool isPad(int k) { return k >= KindPadYellow && k <= KindPadBlue; }
static bool isOrbKind(int k) { return k >= KindOrbYellow && k <= KindOrbGreen; }
static bool isBandPortal(int k) { return k >= KindShip && k <= KindWave; }
static bool botFlies(int mode) { return mode == ModeShip || mode == ModeUfo || mode == ModeWave; }

struct BotBox { float x0, x1, y0, y1; int kind; };

// physics per step (240 per second); corrected from the game while it runs
struct BotPhysics {
    float vx[5] = {1.0465f, 1.29825f, 1.61425f, 1.95f, 2.4f};
    float k = 0.225f;
    float g = 0.2157f;
    float ball = 0.6f;
    float ufo = 0.5f;
};

struct BotState {
    float x = 0.f, y = 105.f, vy = 0.f;
    float floor = 90.f, ceil = 100000.f;
    bool ground = true, flipped = false, mini = false;
    int mode = ModeCube, speed = 1;
    int pad = -1, orb = -1;
};

struct BotPlan {
    std::vector<char> hold;
    std::vector<BotState> state;
    bool safe = false;
};

struct BotBand { float x, floor, ceil; };

static void botFlip(BotState& s) {
    s.flipped = !s.flipped;
    s.vy *= 0.5f;
}

static float botHalf(BotState const& s) {
    return (s.mode == ModeWave ? 5.f : 15.f) * (s.mini ? 0.6f : 1.f);
}

struct BotPlanner {
    static constexpr int HORIZON = 320;
    static constexpr size_t TABLE = 1 << 16;

    std::vector<BotBox> boxes;
    std::vector<std::vector<int>> columns;
    std::vector<float> columnTop;
    std::vector<BotBand> bands;
    BotPhysics phys;
    std::vector<float> deaths;
    std::mt19937 rng{std::random_device{}()};

    struct Node {
        BotState s;
        char option[2];
        char count, next;
        bool prev;
    };
    std::vector<Node> stack;

    struct Slot { uint64_t key = 0; uint32_t stamp = 0; };
    std::vector<Slot> table = std::vector<Slot>(TABLE);
    uint32_t stamp = 0;
    size_t used = 0;

    static int column(float x) { return std::max(0, static_cast<int>(x / 30.f)); }

    void setBoxes(std::vector<BotBox> list) {
        boxes = std::move(list);
        std::sort(boxes.begin(), boxes.end(),
            [](BotBox const& a, BotBox const& b) { return a.x0 < b.x0; });
        columns.clear();
        columnTop.clear();
        for (int i = 0; i < static_cast<int>(boxes.size()); i++) {
            BotBox const& b = boxes[i];
            int first = column(b.x0 - 45.f), last = column(b.x1 + 45.f);
            if (last >= static_cast<int>(columns.size())) {
                columns.resize(last + 1);
                columnTop.resize(last + 1, -1e9f);
            }
            for (int c = first; c <= last; c++) columns[c].push_back(i);
            if (b.kind == KindSolid) {
                for (int c = column(b.x0); c <= column(b.x1); c++) {
                    columnTop[c] = std::max(columnTop[c], b.y1);
                }
            }
        }
    }

    std::vector<int> const& boxesAt(float x) const {
        static std::vector<int> const none;
        int c = column(x);
        return c < static_cast<int>(columns.size()) ? columns[c] : none;
    }

    static bool touches(BotBox const& b, float x, float y, float half) {
        return b.x1 > x - half && b.x0 < x + half && b.y1 > y - half && b.y0 < y + half;
    }

    float topNear(float x) const {
        float best = -1e9f;
        int last = std::min(column(x + 300.f), static_cast<int>(columnTop.size()) - 1);
        for (int c = column(x - 30.f); c <= last; c++) best = std::max(best, columnTop[c]);
        return best;
    }

    static void bandAround(BotState& s, float middle) {
        float height = s.mode == ModeBall ? 240.f : 300.f;
        s.floor = std::max(90.f, std::floor((middle - height / 2.f) / 30.f) * 30.f);
        s.ceil = s.floor + height;
    }

    void band(BotState& s, BotBox const& portal) const {
        for (auto const& b : bands) {
            if (std::abs(b.x - portal.x0) < 1.f) {
                s.floor = b.floor;
                s.ceil = b.ceil;
                return;
            }
        }
        bandAround(s, (portal.y0 + portal.y1) / 2.f);
    }

    float jumpSpeed(BotState const& s) const {
        static float const jump[5] = {10.62f, 11.18f, 11.42f, 11.23f, 11.23f};
        return jump[s.speed] * (s.mini ? 0.8f : 1.f);
    }

    int orbAt(BotState const& s) const {
        float half = botHalf(s);
        for (int i : boxesAt(s.x)) {
            if (isOrbKind(boxes[i].kind) && i != s.orb && touches(boxes[i], s.x, s.y, half)) return i;
        }
        return -1;
    }

    void takeOrb(BotState& s, int kind) const {
        bool gravity = kind == KindOrbBlue || kind == KindOrbGreen;
        s.ground = false;
        if (s.mode == ModeWave) {
            if (gravity) botFlip(s);
            return;
        }
        float jump = jumpSpeed(s) * (s.mode == ModeBall ? 0.7f : 1.f);
        bool ship = s.mode == ModeShip, ufo = s.mode == ModeUfo, ball = s.mode == ModeBall;
        float v = jump;
        if (kind == KindOrbYellow && (ship || ufo)) v = 8.f;
        if (kind == KindOrbPink) v = jump * (ship ? 0.37f : ufo ? 0.42f : ball ? 0.77f : 0.72f);
        if (kind == KindOrbRed) v = jump * (ship ? 1.f : ufo ? 1.02f : ball ? 1.34f : 1.38f);
        if (kind == KindOrbBlue) v = jump * 0.4f;
        if (kind == KindOrbGreen) v = ship ? -jump * 0.7f : ufo ? -8.f : -jump;
        s.vy = v * (s.flipped ? -1.f : 1.f);
        if (gravity) botFlip(s);
    }

    void takePad(BotState& s, int kind) const {
        s.ground = false;
        if (s.mode == ModeWave) {
            if (kind == KindPadBlue) botFlip(s);
            return;
        }
        bool pink = kind == KindPadPink, red = kind == KindPadRed, blue = kind == KindPadBlue;
        float v;
        if (s.mode == ModeBall) v = pink ? 6.72f : red ? 12.f : blue ? 3.84f : 9.6f;
        else if (blue) v = 6.4f;
        else if (s.mode == ModeShip) v = pink ? 5.6f : red ? 10.08f : 16.f;
        else if (s.mode == ModeUfo) v = pink ? 6.4f : red ? 9.6f : 8.f;
        else v = pink ? 10.4f : red ? 20.f : 16.f;
        s.vy = v * (s.mini ? 0.8f : 1.f) * (s.flipped ? -1.f : 1.f);
        if (blue) botFlip(s);
    }

    void enterPortal(BotState& s, BotBox const& b) const {
        int k = b.kind;
        if (k == KindInverse && !s.flipped) botFlip(s);
        if (k == KindNormal && s.flipped) botFlip(s);
        if (k == KindBig) s.mini = false;
        if (k == KindMini) s.mini = true;
        if (k >= KindSpeed0) s.speed = k - KindSpeed0;
        if (k >= KindCube && k <= KindWave) {
            int mode = k - KindCube;
            if (s.mode != mode) {
                s.mode = mode;
                s.vy *= 0.5f;
            }
            if (mode == ModeCube) {
                s.floor = 90.f;
                s.ceil = 100000.f;
            } else {
                band(s, b);
            }
        }
    }

    // advance one step; false means death
    bool move(BotState& s, bool hold, bool prevHold, float margin) const {
        bool click = hold && !prevHold;
        if (click) {
            int orb = orbAt(s);
            if (orb >= 0) {
                s.orb = orb;
                takeOrb(s, boxes[orb].kind);
                click = false;
            }
        }
        float const half = botHalf(s);
        float const dx = phys.vx[s.speed];
        float up = s.flipped ? -1.f : 1.f;
        bool const wave = s.mode == ModeWave;

        if (wave) {
            s.vy = (hold ? up : -up) * dx * (s.mini ? 2.f : 1.f) / phys.k;
        } else {
            float vy = s.vy * up;
            if (s.mode == ModeCube) {
                if (s.ground && hold) vy = jumpSpeed(s);
                vy = std::max(vy - phys.g, -15.f);
            } else if (s.mode == ModeShip) {
                float boost = s.mini ? 1.f / 0.85f : 1.f;
                bool falling = vy < 1.916f;
                float mult = hold ? -1.f : (falling ? 0.8f : 1.2f);
                float extra = hold && falling ? 0.5f : 0.4f;
                vy = std::clamp(vy - phys.g * mult * extra * boost, -6.4f * boost, 8.f * boost);
            } else if (s.mode == ModeBall) {
                if (s.ground && click) {
                    static float const flick[5] = {3.186f, 3.354f, 3.426f, 3.369f, 3.369f};
                    s.vy = flick[s.speed] * up * (s.mini ? 0.8f : 1.f);
                    botFlip(s);
                    up = -up;
                    vy = s.vy * up;
                }
                vy = std::max(vy - phys.g * phys.ball, -15.f);
            } else {
                if (click) vy = s.mini ? 6.f : 7.f;
                vy = std::max(vy - phys.g * phys.ufo, -6.4f);
            }
            s.vy = vy * up;
        }
        s.x += dx;
        s.y += s.vy * phys.k;
        s.ground = false;

        if (s.y - half <= s.floor && (wave || s.vy <= 0.f)) {
            s.y = s.floor + half;
            if (!wave) s.vy = 0.f;
            s.ground = !s.flipped;
        }
        if (s.ceil < 50000.f && s.y + half >= s.ceil && (wave || s.vy >= 0.f)) {
            s.y = s.ceil - half;
            if (!wave) s.vy = 0.f;
            s.ground = s.flipped;
        }
        if (s.mode == ModeCube && s.flipped && s.y > std::max(450.f, topNear(s.x) + 120.f)) return false;

        bool const flyer = botFlies(s.mode);
        float const snap = flyer ? std::clamp(6.f - margin * 0.5f, 4.f, 6.f)
                                 : std::clamp(10.f - margin, 4.f, 10.f);
        float const inner = std::max(4.5f, 4.5f + margin * 0.5f);
        float const wide = half + std::max(0.f, margin);  // never shrink spikes below real hitbox
        auto const& list = boxesAt(s.x);

        // Pass 1: pads and portals
        for (int i : list) {
            BotBox const& b = boxes[i];
            if ((!isPad(b.kind) && b.kind < KindCube) || !touches(b, s.x, s.y, half)) continue;
            if (isPad(b.kind)) {
                if (i > s.pad) {
                    s.pad = i;
                    takePad(s, b.kind);
                }
            } else {
                enterPortal(s, b);
            }
        }
        // Pass 2: solid blocks
        for (int i : list) {
            BotBox const& b = boxes[i];
            if (b.kind != KindSolid || !touches(b, s.x, s.y, half)) continue;
            if (wave) return false;
            float d = s.flipped ? -1.f : 1.f;
            float y = s.y * d, rise = s.vy * d;
            float lo = s.flipped ? -b.y1 : b.y0;
            float hi = s.flipped ? -b.y0 : b.y1;
            if (rise <= 0.f && y - half >= hi - snap) {
                s.y = (hi + half) * d;
                s.vy = 0.f;
                s.ground = true;
            } else if (flyer && rise >= 0.f && y + half <= lo + snap) {
                s.y = (lo - half) * d;
                s.vy = 0.f;
            } else if (s.x + inner > b.x0 && s.x - inner < b.x1 &&
                       s.y + inner > b.y0 && s.y - inner < b.y1) {
                return false;
            }
        }
        // Pass 3: spikes
        for (int i : list) {
            BotBox const& b = boxes[i];
            if (b.kind != KindHazard || b.x1 <= s.x - wide || b.x0 >= s.x + wide) continue;
            if (s.y + wide > b.y0 && s.y - wide < b.y1) return false;
        }
        return true;
    }

    float marginAt(float x, float base) const {
        if (base <= 0.f) return base;
        int hits = 0;
        for (float d : deaths) {
            if (x > d - 100.f && x < d + 30.f) hits++;
        }
        return hits >= 1 && hits < 3 ? base + 1.f : base;
    }

    float gapTarget(BotState const& s) const {
        float target;
        if (gapAhead(s, 260.f, target)) return target;
        gapAhead(s, 100.f, target);
        return target;
    }

    bool gapAhead(BotState const& s, float range, float& out) const {
        float x = s.x, half = botHalf(s);
        std::pair<float, float> walls[96];
        int count = 0;
        int firstColumn = column(x - 15.f);
        int lastColumn = std::min(column(x + range), static_cast<int>(columns.size()) - 1);
        for (int c = firstColumn; c <= lastColumn; c++) {
            for (int i : columns[c]) {
                BotBox const& b = boxes[i];
                if (b.kind > KindHazard || std::max(column(b.x0 - 45.f), firstColumn) != c) continue;
                if (b.x1 <= x - 15.f || b.x0 >= x + range || count == 96) continue;
                walls[count++] = {b.y0 - half - 3.f, b.y1 + half + 3.f};
            }
        }
        std::sort(walls, walls + count);
        float best = s.y, bestCost = 1e9f;
        bool found = false;
        float cursor = s.floor + half;
        float top = std::min(s.ceil, s.floor + 300.f) - half;
        auto consider = [&](float lo, float hi) {
            if (hi < lo) return;
            float room = std::min(30.f, (hi - lo) / 2.f);
            float target = std::clamp(s.y, lo + room, hi - room);
            float cost = std::abs(target - s.y) - std::min(hi - lo, 120.f) * 0.5f;
            if (cost < bestCost) {
                bestCost = cost;
                best = target;
                found = true;
            }
        };
        for (int n = 0; n < count; n++) {
            consider(cursor, std::min(walls[n].first, top));
            cursor = std::max(cursor, walls[n].second);
        }
        consider(cursor, top);
        out = best;
        return found;
    }

    void forgetDead() { stamp++; used = 0; }

    static uint64_t key(int depth, BotState const& s, bool prev) {
        auto q = [](float v) { return static_cast<uint64_t>(std::lround(v) + 32768) & 0xFFFF; };
        bool fine = s.mode == ModeCube || s.mode == ModeBall;
        uint64_t flags = (s.ground ? 1u : 0u) | (prev ? 2u : 0u) | (s.flipped ? 4u : 0u) |
                         (s.mini ? 8u : 0u) | (static_cast<uint64_t>(s.mode) << 4) |
                         (static_cast<uint64_t>(s.speed) << 7);
        return static_cast<uint64_t>(depth) << 44 | q(s.y * (fine ? 4.f : 0.5f)) << 26 |
               q(s.vy * (fine ? 20.f : 2.f)) << 10 | flags;
    }

    static size_t slotOf(uint64_t k) {
        return static_cast<size_t>((k * 0x9E3779B97F4A7C15ull) >> 48) & (TABLE - 1);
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
        used++;
    }

    static void choose(Node& n, bool first) {
        n.option[0] = first;
        n.option[1] = !first;
        n.count = 2;
    }

    void push(BotState const& s, bool prev, int from, int style, bool fineOrbs) {
        int depth = from + static_cast<int>(stack.size());
        Node n{s, {0, 1}, 1, 0, prev};
        bool orb = orbAt(s) >= 0;
        bool random = style == StyleRandom;
        float up = s.flipped ? -1.f : 1.f;

        if (s.mode == ModeShip || s.mode == ModeWave) {
            if (stack.empty() || orb || depth % (s.mode == ModeWave ? 4 : 6) == 0) {
                bool press;
                if (random) {
                    press = rng() % 2 == 0;
                } else {
                    float target = gapTarget(s) + (style == StyleEarly ? 20.f * up : 0.f);
                    float ahead = s.mode == ModeShip ? s.vy * phys.k * 14.f : 0.f;
                    press = (s.y + ahead) * up < target * up;
                }
                choose(n, press);
            } else {
                n.option[0] = prev;
            }
        } else if (s.mode == ModeUfo) {
            if (orb || depth % 6 == 0) {
                bool hop = random ? rng() % 3 == 0
                                  : (s.y + s.vy * phys.k * 20.f) * up < (gapTarget(s) - 10.f * up) * up;
                choose(n, hop);
            }
        } else if (orb) {
            if (prev) {
                n.option[0] = 0;
                n.count = 1;
            } else if (fineOrbs || random || depth % 2 == 0) {
                bool first = random ? (rng() % 2 == 0) : true;
                choose(n, first);
            } else {
                n.option[0] = 0;
                n.count = 1;
            }
        } else if (s.ground) {
            bool first = style == StyleEarly;
            if (random) first = rng() % 2 == 0;
            choose(n, first);
        }
        stack.push_back(n);
    }

    void copyPath(BotPlan& out, bool safe) const {
        out.hold.clear();
        out.state.clear();
        out.safe = safe;
        for (size_t i = 0; i + 1 < stack.size(); i++) {
            out.hold.push_back(stack[i].option[stack[i].next - 1]);
            out.state.push_back(stack[i].s);
        }
    }

    bool search(BotState const& start, bool startHold, int from, int style, float margin,
                int budget, BotPlan& out, bool fineOrbs = false) {
        stack.clear();
        out.hold.clear();
        out.state.clear();
        out.safe = false;
        push(start, startHold, from, style, fineOrbs);
        size_t deepest = 1;
        bool unsaved = false;
        while (!stack.empty() && budget > 0) {
            int depth = from + static_cast<int>(stack.size()) - 1;
            Node& n = stack.back();
            if (depth >= HORIZON && (n.s.ground || botFlies(n.s.mode) || depth >= 2 * HORIZON)) {
                copyPath(out, true);
                return true;
            }
            if (n.next >= n.count) {
                if (unsaved && stack.size() == deepest) {
                    copyPath(out, false);
                    unsaved = false;
                }
                markDead(key(depth, n.s, n.prev));
                stack.pop_back();
                continue;
            }
            bool hold = n.option[static_cast<int>(n.next++)];
            BotState s = n.s;
            budget--;
            if (!move(s, hold, n.prev, marginAt(s.x, margin))) continue;
            if (isDead(key(depth + 1, s, hold))) continue;
            push(s, hold, from, style, fineOrbs);
            if (stack.size() > deepest) {
                deepest = stack.size();
                unsaved = true;
            }
        }
        if (unsaved) copyPath(out, false);
        return false;
    }

    // Center the next click in its safe window:
    // - For ORB clicks: search() picked the earliest safe tick; probe later inside
    //   the same orb and take the midpoint for maximum clearance from ceiling & floor spikes.
    // - For GROUND jumps: StyleLate picked the latest safe tick; probe earlier and take the midpoint.
    void centerClick(BotPlan& plan, bool holding, float margin) {
        int size = static_cast<int>(plan.hold.size());
        auto held = [&](int t) { return t > 0 ? plan.hold[t - 1] != 0 : holding; };
        int j = 0;
        while (j < size && !(plan.hold[j] && !held(j))) j++;
        if (j >= size || j > 120) return;

        int targetOrb = orbAt(plan.state[j]);
        if (targetOrb >= 0) {
            forgetDead();
            BotState sWait = plan.state[j];
            int bestLate = j;
            bool hasBestTail = false;
            BotPlan probeTail;
            std::vector<BotState> waitStates;
            waitStates.push_back(sWait);
            bool prevHold = held(j);
            for (int step = 1; step <= 28; step++) {
                if (!move(sWait, false, prevHold, marginAt(sWait.x, margin))) break;
                prevHold = false;
                waitStates.push_back(sWait);
                if (orbAt(sWait) != targetOrb) break;
                if (step % 2 != 0) continue;
                BotState sClick = sWait;
                if (move(sClick, true, false, marginAt(sClick.x, margin)) &&
                    search(sClick, true, j + step + 1, StyleLate, margin, 2500, probeTail, false)) {
                    bestLate = j + step;
                    hasBestTail = true;
                }
            }
            if (bestLate == j || !hasBestTail) return;
            int mid = (j + bestLate) / 2;
            BotState sMid = waitStates[mid - j];
            if (!move(sMid, true, false, marginAt(sMid.x, margin)) ||
                !search(sMid, true, mid + 1, StyleLate, margin, 3000, probeTail, false)) {
                return;
            }
            plan.hold.resize(j);
            plan.state.resize(j);
            for (int k = j; k < mid; k++) {
                plan.hold.push_back(0);
                plan.state.push_back(waitStates[k - j]);
            }
            plan.hold.push_back(1);
            plan.state.push_back(waitStates[mid - j]);
            plan.hold.insert(plan.hold.end(), probeTail.hold.begin(), probeTail.hold.end());
            plan.state.insert(plan.state.end(), probeTail.state.begin(), probeTail.state.end());
            plan.safe = true;
            return;
        }

        if (!plan.state[j].ground) return;
        for (int n = j + 1; n < size && n <= j + 36; n++) {
            if (plan.hold[n] && !held(n) && orbAt(plan.state[n]) >= 0) return;
        }

        forgetDead();
        BotPlan tail;
        auto clickAt = [&](int t) {
            BotState s = plan.state[t];
            if (held(t) || !s.ground || orbAt(s) >= 0) return false;
            return move(s, true, false, marginAt(s.x, margin)) &&
                   search(s, true, t + 1, StyleLate, margin, 3000, tail, false);
        };
        int early = j;
        while (early >= 4 && early > j - 48 && clickAt(early - 4)) early -= 4;
        int mid = (early + j) / 2;
        if (mid == j || !clickAt(mid)) return;

        plan.hold.resize(mid);
        plan.hold.push_back(1);
        plan.hold.insert(plan.hold.end(), tail.hold.begin(), tail.hold.end());
        plan.state.resize(mid + 1);
        plan.state.insert(plan.state.end(), tail.state.begin(), tail.state.end());
        plan.safe = true;
    }

    BotPlan make(BotState const& start, bool holding, int style) {
        BotPlan best;
        // Non-negative margins only: never plan a path that clips inside a real spike
        for (float margin : {4.f, 2.f, 1.f, 0.f}) {
            forgetDead();
            BotPlan plan;
            int budget = botFlies(start.mode) ? 16000 : 14000;
            if (search(start, holding, 0, style, margin, budget, plan, false)) {
                if (style == StyleLate && (start.mode == ModeCube || start.mode == ModeBall)) {
                    centerClick(plan, holding, margin);
                }
                return plan;
            }
            if (plan.hold.size() > best.hold.size()) best = std::move(plan);
        }
        // rescue pass 1: early jumps for tight floating ledges
        if (style == StyleLate && start.mode == ModeCube) {
            forgetDead();
            BotPlan rescue;
            if (search(start, holding, 0, StyleEarly, 0.f, 14000, rescue, false)) {
                return rescue;
            }
            if (rescue.hold.size() > best.hold.size()) best = std::move(rescue);
        }
        // rescue pass 2: 1-tick orb precision for ultra-tight orb corridors
        if (!botFlies(start.mode)) {
            forgetDead();
            BotPlan fine;
            if (search(start, holding, 0, style, 0.f, 16000, fine, true)) {
                if (style == StyleLate && (start.mode == ModeCube || start.mode == ModeBall)) {
                    centerClick(fine, holding, 0.f);
                }
                return fine;
            }
            if (fine.hold.size() > best.hold.size()) best = std::move(fine);
        }
        return best;
    }
};

// ===================== LEARNER (plain C++) =====================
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
    int cut = 0, styleEnd = 0, style = StyleLate;

    static bool heldAt(std::vector<int> const& flips, int tick) {
        auto n = std::upper_bound(flips.begin(), flips.end(), tick) - flips.begin();
        return n % 2 == 1;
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

    int styleAt(int tick) const { return tick < styleEnd ? style : StyleLate; }

    void restart() {
        run.clear();
        held = false;
    }

    void finish(int tick) {
        tries++;
        bool drifted = tick < cut - unit || (solved && tick < bestTick);
        if (drifted || tick > bestTick + 2 * unit) {
            best = run;
            bestTick = tick;
            solved = false;
            fails = 0;
        } else {
            fails++;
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

    // Keep centered StyleLate as the primary strategy; vary only occasionally when stuck
    void plan() {
        cut = styleEnd = 0;
        style = StyleLate;
        if (solved || bestTick <= 0) return;
        static int const back[] = {120, 180, 240, 320, 180, 280, 400, 520, 640, 864, 1200, 1600};
        cut = std::max(0, bestTick - back[fails % 12] * unit);
        if (fails % 4 == 2) style = StyleEarly;
        else if (fails % 4 == 3) style = StyleRandom;
        else style = StyleLate;
        styleEnd = bestTick + 20 * unit;
    }

    std::string save(std::vector<float> const& deaths, std::vector<BotBand> const& bands) const {
        std::ostringstream out;
        out << bestTick << ' ' << solved << ' ' << tries << ' ' << bestPercent
            << ' ' << deaths.size();
        for (float d : deaths) out << ' ' << static_cast<int>(d);
        out << " B2 " << bands.size();
        for (auto const& b : bands) out << ' ' << b.x << ' ' << b.floor << ' ' << b.ceil;
        for (int f : best) out << ' ' << f;
        return out.str();
    }

    void load(std::string const& text, std::vector<float>& deaths, std::vector<BotBand>& bands) {
        std::istringstream in(text);
        best.clear();
        deaths.clear();
        bands.clear();
        bestTick = fails = tries = 0;
        bestPercent = 0.f;
        solved = false;
        size_t count = 0;
        if (in >> bestTick >> solved >> tries >> bestPercent >> count) {
            for (size_t i = 0; i < count && i < 100; i++) {
                int d = 0;
                if (in >> d) deaths.push_back(static_cast<float>(d));
            }
            std::string tag;
            bool current = (in >> tag) && tag == "B2";
            size_t portals = 0;
            if (current) in >> portals;
            else portals = std::strtoul(tag.c_str(), nullptr, 10);
            for (size_t i = 0; i < portals && i < 40; i++) {
                BotBand b{};
                if (in >> b.x >> b.floor >> b.ceil && current) bands.push_back(b);
            }
            for (int f; in >> f;) best.push_back(f);
            if (!current && !solved) {
                best.clear();
                deaths.clear();
                bestTick = tries = 0;
                bestPercent = 0.f;
            }
        }
        plan();
        restart();
    }
};
// =================== PLAIN C++ END ===================

static BotPlanner g_planner;
static BotLearner g_learner;
static bool g_enabled = true;
static bool g_showPath = true;
static bool g_botInput = false;
static bool g_died = false;
static bool g_skipTry = false;

static std::string saveKey(GJGameLevel* level) {
    return "plan3-" + std::to_string(level->m_levelID.value());
}

static void setGameSpeed(float speed) {
    CCDirector::sharedDirector()->getScheduler()->setTimeScale(speed);
}

static int botKind(GameObject* o) {
    if (o->m_isNoTouch) return -1;
    switch (o->m_objectID) {
    case 200: return KindSpeed0;
    case 201: return KindSpeed1;
    case 202: return KindSpeed2;
    case 203: return KindSpeed3;
    case 1334: return KindSpeed4;
    }
    int t = static_cast<int>(o->m_objectType);
    auto is = [t](GameObjectType type) { return t == static_cast<int>(type); };
    if (is(GameObjectType::Solid) || is(GameObjectType::Slope)) return KindSolid;
    if (is(GameObjectType::Hazard) || is(GameObjectType::AnimatedHazard)) return KindHazard;
    if (is(GameObjectType::ShipPortal)) return KindShip;
    if (is(GameObjectType::CubePortal)) return KindCube;
    if (is(GameObjectType::InverseGravityPortal)) return KindInverse;
    if (is(GameObjectType::YellowJumpPad)) return KindPadYellow;
    if (is(GameObjectType::PinkJumpPad)) return KindPadPink;
    if (is(GameObjectType::RedJumpPad)) return KindPadRed;
    if (is(GameObjectType::GravityPad)) return KindPadBlue;
    if (is(GameObjectType::YellowJumpRing)) return KindOrbYellow;
    if (is(GameObjectType::PinkJumpRing)) return KindOrbPink;
    if (is(GameObjectType::RedJumpRing)) return KindOrbRed;
    if (is(GameObjectType::GravityRing)) return KindOrbBlue;
    if (is(GameObjectType::GreenRing)) return KindOrbGreen;
    if (t == 4) return KindNormal;
    if (t == 16) return KindBall;
    if (t == 17) return KindBig;
    if (t == 18) return KindMini;
    if (t == 19) return KindUfo;
    if (t == 26) return KindWave;
    return -1;
}

static int botModeOf(PlayerObject* p) {
    if (p->m_isShip) return ModeShip;
    if (p->m_isBall) return ModeBall;
    if (p->m_isBird) return ModeUfo;
    if (p->m_isDart) return ModeWave;
    return ModeCube;
}

static int botSpeed(PlayerObject* p) {
    float s = p->m_playerSpeed;
    return s < 0.8f ? 0 : s < 1.0f ? 1 : s < 1.2f ? 2 : s < 1.4f ? 3 : 4;
}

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
        int skipUntil = -1;
        bool clickNext = false;
        bool releaseNext = false;
        int pendingOrb = -1;
        int pendingOrbTicks = 0;
        float pendingOrbVy = 0.f;
        bool pendingOrbFlipped = false;
        std::array<int, 8> usedOrbs = {-1, -1, -1, -1, -1, -1, -1, -1};
        int usedOrbHead = 0;
        int portal = -1;
        int restSteps = 0;
        bool built = false;
        bool holding = false;
        bool practice = false;
        bool wasGround = false;
        int lastTick = -1;
        int startTick = -1;
        int guessHold = 0;
        int cooldown = 0;
        int noise = 0;
        bool measured = false, lastAir = false, lastFlipped = false;
        int lastMode = 0, lastSpeed = 1;
        float lastX = 0.f, lastY = 0.f, lastVy = 0.f;
        CCDrawNode* path = nullptr;
    };

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) this->botTick();
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    void handleButton(bool down, int button, bool isPlayer1) {
        if (g_enabled && !g_botInput && button == 1 && PlayLayer::get()) return;
        GJBaseGameLayer::handleButton(down, button, isPlayer1);
    }

    void botHold(bool down) {
        if (m_fields->holding == down) return;
        m_fields->holding = down;
        g_botInput = true;
        this->handleButton(down, 1, true);
        g_botInput = false;
    }

    // NOTE: helpers accessing m_fields-> must NOT be const (Geode 6 / Clang 21)
    void markOrbUsed(int orb) {
        if (orb < 0) return;
        m_fields->usedOrbs[m_fields->usedOrbHead] = orb;
        m_fields->usedOrbHead = (m_fields->usedOrbHead + 1) % 8;
    }

    bool wasOrbUsed(int orb) {
        for (int u : m_fields->usedOrbs) {
            if (u == orb) return true;
        }
        return false;
    }

    int freshOrbAt(BotState const& s, float extra = 0.f) {
        float half = botHalf(s) + extra;
        for (int i : g_planner.boxesAt(s.x)) {
            BotBox const& b = g_planner.boxes[i];
            if (isOrbKind(b.kind) && !this->wasOrbUsed(i) &&
                BotPlanner::touches(b, s.x, s.y, half)) {
                return i;
            }
        }
        return -1;
    }

    bool orbActuallyFired(BotState const& now) {
        if (m_fields->pendingOrb < 0) return false;
        if (now.flipped != m_fields->pendingOrbFlipped) return true;
        float dv = (now.vy - m_fields->pendingOrbVy) * (m_fields->pendingOrbFlipped ? -1.f : 1.f);
        return dv > 4.f;
    }

    void botTick() {
        auto pl = PlayLayer::get();
        if (!pl || static_cast<GJBaseGameLayer*>(pl) != this) return;

        auto p = m_player1;
        if (!g_enabled || !p) {
            setGameSpeed(1.f);
            this->botHold(false);
            g_skipTry = true;
            return;
        }
        if (p->m_isDead) g_died = true;
        if (g_died) return;

        int progress = static_cast<int>(m_gameState.m_currentProgress);
        if (m_fields->startTick < 0) m_fields->startTick = progress;
        int tick = progress - m_fields->startTick;
        if (tick == m_fields->lastTick) return;
        if (m_fields->lastTick >= 0) g_learner.unit = std::clamp(tick - m_fields->lastTick, 1, 4);
        m_fields->lastTick = tick;
        m_fields->calls++;

        bool practice = pl->m_isPracticeMode;
        m_fields->practice = practice;
        bool learning = !practice && !g_learner.solved;
        setGameSpeed(learning && tick + 180 < g_learner.cut ? 4.f : 1.f);

        if (!m_fields->built) this->botBuildWorld();
        this->botMeasure(p);

        auto guess = [&] { return this->botDecide(p, tick); };
        this->botHold(practice ? guess() : g_learner.step(tick, guess));
    }

    void botBuildWorld() {
        std::vector<BotBox> list;
        for (auto* o : CCArrayExt<GameObject*>(m_objects)) {
            if (!o) continue;
            int kind = botKind(o);
            if (kind < 0) continue;
            CCRect r = o->getObjectRect();
            list.push_back({r.getMinX(), r.getMaxX(), r.getMinY(), r.getMaxY(), kind});
        }
        g_planner.setBoxes(std::move(list));
        m_fields->built = true;
    }

    void botMeasure(PlayerObject* p) {
        float x = p->getPositionX(), y = p->getPositionY();
        float vy = static_cast<float>(p->m_yVelocity);
        bool air = !p->m_isOnGround, flipped = p->m_isUpsideDown;
        int mode = botModeOf(p), speed = botSpeed(p);
        float size = p->m_vehicleSize < 1.f ? 0.6f : 1.f;
        BotPhysics& ph = g_planner.phys;

        for (int i : g_planner.boxesAt(x)) {
            BotBox const& b = g_planner.boxes[i];
            if (isBandPortal(b.kind) && BotPlanner::touches(b, x, y, 15.f * size)) m_fields->portal = i;
        }
        if (m_fields->measured && size == 1.f) {
            float dx = x - m_fields->lastX;
            if (speed == m_fields->lastSpeed && dx > 0.7f && dx < 3.f) {
                ph.vx[speed] += 0.25f * (dx - ph.vx[speed]);
            }
            if (air && m_fields->lastAir && mode == m_fields->lastMode &&
                flipped == m_fields->lastFlipped && mode != ModeWave) {
                if (std::abs(vy) > 4.f) {
                    float k = (y - m_fields->lastY) / vy;
                    if (k > 0.18f && k < 0.3f) ph.k += 0.2f * (k - ph.k);
                }
                float g = (m_fields->lastVy - vy) * (flipped ? -1.f : 1.f);
                if (mode == ModeCube && g > 0.18f && g < 0.25f) ph.g += 0.2f * (g - ph.g);
                if (mode == ModeBall && g > 0.08f && g < 0.2f) ph.ball += 0.2f * (g / ph.g - ph.ball);
                if (mode == ModeUfo && g > 0.06f && g < 0.2f) ph.ufo += 0.1f * (g / ph.g - ph.ufo);
            }
        }
        bool resting = m_fields->measured && botFlies(mode) && mode == m_fields->lastMode &&
                       std::abs(y - m_fields->lastY) < 0.01f && std::abs(vy) < 0.01f;
        m_fields->restSteps = resting ? m_fields->restSteps + 1 : 0;
        if (m_fields->restSteps == 3) this->botLearnBand(x, y, 15.f * size);

        m_fields->measured = true;
        m_fields->lastX = x;
        m_fields->lastY = y;
        m_fields->lastVy = vy;
        m_fields->lastAir = air;
        m_fields->lastFlipped = flipped;
        m_fields->lastMode = mode;
        m_fields->lastSpeed = speed;
    }

    void botLearnBand(float x, float y, float half) {
        int index = m_fields->portal;
        if (index < 0 || index >= static_cast<int>(g_planner.boxes.size())) return;
        BotBox const& portal = g_planner.boxes[index];
        BotState band;
        band.mode = portal.kind - KindCube;
        g_planner.band(band, portal);
        bool top = y > (band.floor + band.ceil) / 2.f;
        float edge = top ? y + half : y - half;
        float snapped = std::round(edge / 30.f) * 30.f;
        if (std::abs(edge - snapped) > 1.f) return;
        edge = snapped;
        for (int i : g_planner.boxesAt(x)) {
            BotBox const& b = g_planner.boxes[i];
            if (b.kind == KindSolid && b.x1 > x - half && b.x0 < x + half &&
                std::abs((top ? b.y0 : b.y1) - edge) < 2.f) {
                return;
            }
        }
        float height = band.ceil - band.floor;
        float floor = top ? std::max(90.f, edge - height) : edge;
        float ceil = top ? edge : edge + height;
        if (std::abs(floor - band.floor) < 1.f && std::abs(ceil - band.ceil) < 1.f) return;
        for (auto& b : g_planner.bands) {
            if (std::abs(b.x - portal.x0) < 1.f) {
                b.floor = floor;
                b.ceil = ceil;
                return;
            }
        }
        g_planner.bands.push_back({portal.x0, floor, ceil});
    }

    bool botDecide(PlayerObject* p, int tick) {
        int style = m_fields->practice ? StyleLate : g_learner.styleAt(tick);
        bool planned = !p->m_isRobot && !p->m_isSpider && !p->m_isSwing;
        return planned ? this->botFollow(p, style) : this->botRules(p, style);
    }

    BotState botRealState(PlayerObject* p) {
        BotState now;
        now.x = p->getPositionX();
        now.y = p->getPositionY();
        now.vy = static_cast<float>(p->m_yVelocity);
        now.ground = p->m_isOnGround;
        now.flipped = p->m_isUpsideDown;
        now.mini = p->m_vehicleSize < 1.f;
        now.mode = botModeOf(p);
        now.speed = botSpeed(p);
        now.orb = m_fields->usedOrbs[(m_fields->usedOrbHead + 7) % 8];
        for (int i : g_planner.boxesAt(now.x)) {
            BotBox const& b = g_planner.boxes[i];
            if (isPad(b.kind) && BotPlanner::touches(b, now.x, now.y, botHalf(now))) {
                now.pad = std::max(now.pad, i);
            }
        }
        if (now.mode != ModeCube) {
            int index = m_fields->portal;
            if (index >= 0 && index < static_cast<int>(g_planner.boxes.size()) &&
                g_planner.boxes[index].kind - KindCube == now.mode) {
                g_planner.band(now, g_planner.boxes[index]);
            } else {
                BotPlanner::bandAround(now, now.y);
            }
        }
        return now;
    }

    static bool botOff(BotPlan const& plan, int i, BotState const& now, float& outDy) {
        float dy = 1e9f, dv = 1e9f;
        for (int n = std::max(0, i - 1); n <= i + 1 && n < static_cast<int>(plan.state.size()); n++) {
            dy = std::min(dy, std::abs(now.y - plan.state[n].y));
            dv = std::min(dv, std::abs(now.vy - plan.state[n].vy));
        }
        outDy = dy;
        return dy > 2.f || dv > 1.5f;
    }

    static bool planClicksOrbNextTick(BotPlan const& plan, int i, int orb) {
        int size = static_cast<int>(plan.hold.size());
        int n = i + 1;
        if (n < size && plan.hold[n] && !plan.hold[i]) {
            return g_planner.orbAt(plan.state[n]) == orb;
        }
        return false;
    }

    bool botFollow(PlayerObject* p, int style) {
        BotState now = this->botRealState(p);
        BotPlan& plan = m_fields->plan;
        int call = m_fields->calls;
        int size = static_cast<int>(plan.hold.size());
        float reach = g_planner.phys.vx[now.speed] * 0.5f;

        int i = std::max(m_fields->lastStep, 0);
        while (i + 1 < size && plan.state[i + 1].x <= now.x + reach) i++;

        bool justLanded = now.ground && !m_fields->wasGround && !botFlies(now.mode);
        m_fields->wasGround = now.ground;

        bool fresh = call == m_fields->lastPlanCall + 1;
        int age = call - m_fields->madeCall;
        bool usedUp = size == 0 || now.x > plan.state[size - 1].x + reach;
        bool stale = !fresh || (size > 0 && now.x < plan.state[0].x - 5.f);
        if (!stale) {
            if (usedUp) {
                stale = age >= 2;
            } else {
                BotState const& expect = plan.state[i];
                bool changed = expect.mode != now.mode || expect.flipped != now.flipped ||
                               expect.mini != now.mini || expect.speed != now.speed ||
                               (now.mode != ModeCube && std::abs(expect.ceil - now.ceil) > 1.f);
                float dy = 0.f;
                bool off = botOff(plan, i, now, dy);
                bool farOff = dy > 5.f;
                bool clickSoon = false;
                for (int n = i; n < i + 24 && n < size; n++) clickSoon = clickSoon || plan.hold[n];
                bool lookFurther = i > BotPlanner::HORIZON / 3 && (botFlies(now.mode) || !clickSoon);
                bool urgent = changed || farOff || (off && now.ground && !botFlies(now.mode));
                if (justLanded && age >= 4 && m_fields->pendingOrb < 0) {
                    bool clickNow = false;
                    for (int n = i; n < i + 3 && n < size; n++) clickNow = clickNow || plan.hold[n];
                    if (!clickNow || !plan.safe) urgent = true;
                }
                stale = urgent ? age >= 2 : (off || lookFurther) && age >= m_fields->wait;
            }
        }
        if (stale) {
            auto begin = std::chrono::steady_clock::now();
            plan = g_planner.make(now, m_fields->holding, style);
            float ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            m_fields->wait = std::clamp(static_cast<int>(ms * 5.f), 6, 16);
            m_fields->madeCall = call;
            m_fields->lastStep = -1;
            m_fields->skipUntil = -1;
            size = static_cast<int>(plan.hold.size());
            usedUp = size == 0;
            i = 0;
            this->botDrawPlan();
        }
        m_fields->lastPlanCall = call;

        bool flyHold = now.mode == ModeShip || now.mode == ModeWave;
        bool want = false, newClick = false;
        if (usedUp) {
            want = flyHold && m_fields->holding;
        } else {
            for (int n = std::clamp(m_fields->lastStep + 1, 0, i); n <= i; n++) {
                if (!plan.hold[n] || n <= m_fields->skipUntil) continue;
                if (n == 0 ? !m_fields->holding : !plan.hold[n - 1]) newClick = true;
                want = true;
            }
            if (flyHold) want = plan.hold[i];
        }
        m_fields->lastStep = i;

        // 1) Confirm pending orb click against GD's actual velocity/gravity change
        if (m_fields->pendingOrb >= 0) {
            int pOrb = m_fields->pendingOrb;
            if (pOrb >= static_cast<int>(g_planner.boxes.size())) {
                m_fields->pendingOrb = -1;
                m_fields->pendingOrbTicks = 0;
            } else if (this->orbActuallyFired(now)) {
                this->markOrbUsed(pOrb);
                m_fields->pendingOrb = -1;
                m_fields->pendingOrbTicks = 0;
                m_fields->jumpHold = 0;
                m_fields->skipUntil = std::max(m_fields->skipUntil, i + 6);
                m_fields->releaseNext = true;
                return false;
            } else {
                m_fields->pendingOrbTicks++;
                bool stillIn = BotPlanner::touches(
                    g_planner.boxes[pOrb], now.x, now.y, botHalf(now) + 2.f);
                if (!stillIn || m_fields->pendingOrbTicks > 12) {
                    m_fields->pendingOrb = -1;
                    m_fields->pendingOrbTicks = 0;
                } else if (m_fields->pendingOrbTicks >= 4 && m_fields->pendingOrbTicks % 2 == 0) {
                    m_fields->clickNext = true;
                    return false;
                }
            }
        }

        // 2) Forced release right after a confirmed orb
        if (m_fields->releaseNext) {
            m_fields->releaseNext = false;
            return false;
        }

        // 3) Forced release->press edge for a queued click
        if (m_fields->clickNext) {
            m_fields->clickNext = false;
            want = true;
            int orbNow = this->freshOrbAt(now);
            if (orbNow >= 0 && !flyHold) {
                m_fields->pendingOrb = orbNow;
                m_fields->pendingOrbTicks = 0;
                m_fields->pendingOrbVy = now.vy;
                m_fields->pendingOrbFlipped = now.flipped;
            }
            return want;
        }

        int orb = this->freshOrbAt(now);
        // 4) Inside a fresh orb: fire only on the plan's centered tick (or 1 tick early max)
        bool orbFire = !flyHold && orb >= 0 && (want || (!usedUp && planClicksOrbNextTick(plan, i, orb)));
        if (orbFire) {
            if (m_fields->holding) {
                m_fields->clickNext = true;
                m_fields->jumpHold = 0;
                return false;
            }
            m_fields->pendingOrb = orb;
            m_fields->pendingOrbTicks = 0;
            m_fields->pendingOrbVy = now.vy;
            m_fields->pendingOrbFlipped = now.flipped;
            m_fields->jumpHold = 0;
            return true;
        }

        // 5) Wait to press an air/orb click until actually inside the orb hitbox
        if (!flyHold && !now.ground && orb < 0 && want && newClick &&
            (now.mode == ModeCube || now.mode == ModeBall) &&
            this->freshOrbAt(now, 6.f) >= 0) {
            m_fields->jumpHold = 0;
            return false;
        }

        // 6) Release right before touching a fresh orb so the click is a clean rising edge
        if (!flyHold && !now.ground && m_fields->holding && orb < 0 && !want &&
            (now.mode == ModeCube || now.mode == ModeBall) &&
            this->freshOrbAt(now, 4.f) >= 0) {
            m_fields->jumpHold = 0;
            return false;
        }

        // 7) A new click needs the button released first
        if (want && newClick && m_fields->holding && !flyHold) {
            m_fields->clickNext = true;
            m_fields->jumpHold = 0;
            return false;
        }

        if (flyHold || now.mode == ModeUfo) {
            m_fields->jumpHold = 0;
        } else {
            if (want && orb < 0 && now.ground) m_fields->jumpHold = 4;
            if (m_fields->jumpHold > 0) {
                m_fields->jumpHold--;
                float rise = now.vy * (now.flipped ? -1.f : 1.f);
                if (!now.ground && rise > (now.mode == ModeCube ? 3.5f : 1.f)) m_fields->jumpHold = 0;
                else want = true;
            }
        }
        return want;
    }

    bool botRules(PlayerObject* p, int style) {
        if (m_fields->guessHold > 0) {
            m_fields->guessHold--;
            return true;
        }
        BotState now = this->botRealState(p);
        int orb = this->freshOrbAt(now);
        if (orb >= 0) {
            if (m_fields->holding) return false;
            this->markOrbUsed(orb);
            return true;
        }
        float half = botHalf(now), front = now.x + half;
        bool want = false;

        if (p->m_isSwing) {
            now.mode = ModeShip;
            BotPlanner::bandAround(now, now.y);
            float target = g_planner.gapTarget(now);
            float future = now.y + now.vy * g_planner.phys.k * 24.f;
            if (!m_fields->holding && m_fields->cooldown == 0) {
                want = (future < target) != now.flipped;
                if (want) m_fields->cooldown = 24;
            }
            if (m_fields->cooldown > 0) m_fields->cooldown--;
        } else if (now.ground) {
            float dir = now.flipped ? -1.f : 1.f;
            float bottom = now.y * dir - half;
            for (float probe : {front + 10.f, front + 55.f}) {
                for (int i : g_planner.boxesAt(probe)) {
                    BotBox const& b = g_planner.boxes[i];
                    if (b.x1 <= now.x - half || b.kind > KindHazard) continue;
                    float lo = dir > 0 ? b.y0 : -b.y1;
                    float hi = dir > 0 ? b.y1 : -b.y0;
                    if (hi <= bottom + 4.f || lo >= bottom + half * 2 + 15.f) continue;
                    float gap = b.x0 - front;
                    if (gap > -2.f && gap < 48.f) want = true;
                }
            }
            if (want && p->m_isRobot) m_fields->guessHold = 48;
        }

        if (style == StyleRandom) {
            if (m_fields->noise == 0 && g_planner.rng() % 90 == 0) m_fields->noise = 8;
            if (m_fields->noise > 0) {
                m_fields->noise--;
                want = !want;
            }
        }
        return want;
    }

    void botDrawPlan() {
        if (!m_fields->path) {
            auto node = CCDrawNode::create();
            m_objectLayer->addChild(node, 10000);
            m_fields->path = node;
        }
        m_fields->path->clear();
        auto const& states = m_fields->plan.state;
        if (!g_showPath) return;
        auto line = ccc4f(0.3f, 1.f, 0.3f, 0.9f);
        auto edge = ccc4f(1.f, 1.f, 0.2f, 0.8f);
        for (size_t n = 4; n < states.size(); n += 4) {
            BotState const& a = states[n - 4];
            BotState const& b = states[n];
            m_fields->path->drawSegment({a.x, a.y}, {b.x, b.y}, 1.5f, line);
            if (b.mode != ModeCube) {
                m_fields->path->drawSegment({a.x, b.floor}, {b.x, b.floor}, 1.f, edge);
                m_fields->path->drawSegment({a.x, b.ceil}, {b.x, b.ceil}, 1.f, edge);
            }
        }
    }

    void botEndAttempt() {
        auto pl = PlayLayer::get();
        this->botHold(false);
        if (g_died && !g_skipTry && g_enabled && pl && !pl->m_isPracticeMode &&
            m_fields->lastTick > 0) {
            if (m_player1) {
                g_planner.deaths.push_back(m_player1->getPositionX());
                if (g_planner.deaths.size() > 30) g_planner.deaths.erase(g_planner.deaths.begin());
            }
            g_learner.finish(m_fields->lastTick);
            Mod::get()->setSavedValue<std::string>(saveKey(pl->m_level),
                                                   g_learner.save(g_planner.deaths, g_planner.bands));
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
        m_fields->plan.safe = false;
        if (m_fields->path) m_fields->path->clear();
        m_fields->calls = 0;
        m_fields->lastPlanCall = -10;
        m_fields->madeCall = 0;
        m_fields->lastStep = -1;
        m_fields->wait = 12;
        m_fields->jumpHold = 0;
        m_fields->skipUntil = -1;
        m_fields->clickNext = false;
        m_fields->releaseNext = false;
        m_fields->pendingOrb = -1;
        m_fields->pendingOrbTicks = 0;
        m_fields->pendingOrbVy = 0.f;
        m_fields->pendingOrbFlipped = false;
        m_fields->usedOrbs.fill(-1);
        m_fields->usedOrbHead = 0;
        m_fields->portal = -1;
        m_fields->restSteps = 0;
        m_fields->built = false;
        m_fields->wasGround = false;
        m_fields->measured = false;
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
        g_showPath = Mod::get()->getSavedValue<bool>("show-path", true);
        g_learner.load(Mod::get()->getSavedValue<std::string>(saveKey(level), ""),
                       g_planner.deaths, g_planner.bands);
        g_died = g_skipTry = false;
        return PlayLayer::init(level, dontCreateObjects);
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        if (g_died || !player || !player->m_isDead) return;
        g_died = true;
        if (g_enabled && !g_skipTry && !m_isPracticeMode) {
            g_learner.bestPercent = std::max(g_learner.bestPercent, this->getCurrentPercent());
        }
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
            Mod::get()->setSavedValue<std::string>(saveKey(m_level),
                                                   g_learner.save(g_planner.deaths, g_planner.bands));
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
            text = "Auto: try " + std::to_string(g_learner.tries + 1) + "  best " +
                   std::to_string(static_cast<int>(g_learner.bestPercent)) + "%";
        }
        m_fields->label->setString(text.c_str());
    }
};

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
        addButton("Clear path", 60.f, menu_selector(AutoPauseLayer::onClearPath));
        addButton(g_showPath ? "Line: ON" : "Line: OFF", 95.f,
                  menu_selector(AutoPauseLayer::onToggleLine));
    }

    void onToggleAuto(CCObject* sender) {
        g_enabled = !g_enabled;
        g_skipTry = true;
        Mod::get()->setSavedValue<bool>("enabled", g_enabled);
        botRelabel(sender, g_enabled ? "Auto: ON" : "Auto: OFF");
    }

    void onToggleLine(CCObject* sender) {
        g_showPath = !g_showPath;
        Mod::get()->setSavedValue<bool>("show-path", g_showPath);
        botRelabel(sender, g_showPath ? "Line: ON" : "Line: OFF");
    }

    static void botRelabel(CCObject* sender, char const* text) {
        auto button = static_cast<CCMenuItemSpriteExtra*>(sender);
        static_cast<ButtonSprite*>(button->getNormalImage())->setString(text);
    }

    void onClearPath(CCObject*) {
        if (auto pl = PlayLayer::get()) {
            g_learner.load("", g_planner.deaths, g_planner.bands);
            g_skipTry = true;
            Mod::get()->setSavedValue<std::string>(saveKey(pl->m_level), "");
        }
    }
};
