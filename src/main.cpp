// Auto play for Geometry Dash 2.2091 (Geode 6).
// Cube, ship, ball, UFO and wave, with pads, orbs, gravity, mini and speed portals.
//
// 1) PLANNER: reads the level's real hitboxes, simulates ahead and clicks
//    only when not clicking would end badly. Plans end on solid footing.
// 2) LEARNER: if the real game still disagrees, it rewinds a little, tries
//    another route and leaves more room at that spot.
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
    KindSpeed0, KindSpeed1, KindSpeed2, KindSpeed3, KindSpeed4,         // speed portals
    KindMirrorInverse, KindMirrorNormal                                 // mirror portals (reverse travel)
};
enum BotStyle { StyleLate, StyleEarly, StyleRandom };

static bool isPad(int k) { return k >= KindPadYellow && k <= KindPadBlue; }
static bool isOrbKind(int k) { return k >= KindOrbYellow && k <= KindOrbGreen; }
static bool isBandPortal(int k) { return k >= KindShip && k <= KindWave; }
static bool botFlies(int mode) { return mode == ModeShip || mode == ModeUfo || mode == ModeWave; }

struct BotBox { float x0, x1, y0, y1; int kind; };

// physics per step (240 per second); corrected from the game while it runs
struct BotPhysics {
    float vx[5] = {1.0465f, 1.29825f, 1.61425f, 1.95f, 2.4f};  // forward, by speed
    float k = 0.225f;    // units moved per 1.0 of y velocity
    float g = 0.2157f;   // cube gravity
    float ball = 0.6f;   // ball gravity as a share of cube gravity
    float ufo = 0.5f;    // UFO gravity share
};

struct BotState {
    float x = 0.f, y = 105.f, vy = 0.f;  // positive vy is up on the screen
    float floor = 90.f, ceil = 100000.f;
    bool ground = true, flipped = false, mini = false;
    bool left = false;                   // mirror portal: travel is right-to-left
    int mode = ModeCube, speed = 1;
    int pad = -1, orb = -1;              // the last pad and orb used
};

struct BotPlan {
    std::vector<char> hold;       // input for each step ahead
    std::vector<BotState> state;  // expected state before that step
};

struct BotBand { float x, floor, ceil; };  // a band seen in the game

static void botFlip(BotState& s) {
    s.flipped = !s.flipped;
    s.vy *= 0.5f;
}

static float botHalf(BotState const& s) {
    return (s.mode == ModeWave ? 5.f : 15.f) * (s.mini ? 0.6f : 1.f);
}

struct BotPlanner {
    static constexpr int HORIZON = 360;  // 1.5s lookahead (covers full pad arcs + landing)
    static constexpr size_t TABLE = 1 << 16;

    std::vector<BotBox> boxes;              // sorted by x0
    std::vector<std::vector<int>> columns;  // boxes near each 30-unit column
    std::vector<float> columnTop;           // highest block in each column
    std::vector<BotBand> bands;             // bands learned from the game
    BotPhysics phys;
    std::vector<float> deaths;              // x of past deaths
    std::mt19937 rng{std::random_device{}()};

    struct Node {
        BotState s;
        char option[2];
        char count, next;
        bool prev;
    };
    std::vector<Node> stack;  // reused, so searching does not allocate

    struct Slot { uint64_t key = 0; uint32_t stamp = 0; };
    std::vector<Slot> table = std::vector<Slot>(TABLE);  // states proven deadly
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

    // boxes that can touch a player at x
    std::vector<int> const& boxesAt(float x) const {
        static std::vector<int> const none;
        int c = column(x);
        return c < static_cast<int>(columns.size()) ? columns[c] : none;
    }

    static bool touches(BotBox const& b, float x, float y, float half) {
        return b.x1 > x - half && b.x0 < x + half && b.y1 > y - half && b.y0 < y + half;
    }

    // true if there is solid floor (or level ground/ceiling) supporting the player at checkX
    bool hasFloorUnder(BotState const& s, float checkX) const {
        float half = botHalf(s);
        float d = s.flipped ? -1.f : 1.f;
        float feet = s.y * d - half;
        float base = s.flipped ? -s.ceil : s.floor;
        if (std::abs(feet - base) < 4.f) return true;
        for (int i : boxesAt(checkX)) {
            BotBox const& b = boxes[i];
            if (b.kind != KindSolid) continue;
            if (b.x0 > checkX || b.x1 < checkX) continue;
            float hi = s.flipped ? -b.y0 : b.y1;
            if (std::abs(hi - feet) < 6.f) return true;
        }
        return false;
    }

    // highest block around x, used for upside-down flights (looks in the travel direction)
    float topNear(float x, bool left) const {
        float best = -1e9f;
        int lo = column(left ? x - 260.f : x - 30.f);
        int hi = column(left ? x + 30.f : x + 260.f);
        int last = std::min(hi, static_cast<int>(columnTop.size()) - 1);
        for (int c = lo; c <= last; c++) best = std::max(best, columnTop[c]);
        return best;
    }

    // floor and ceiling around a height, sized for the mode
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

    // an unused orb that a click would take right now, or -1
    int orbAt(BotState const& s, float extra = 0.f) const {
        float half = botHalf(s) + extra;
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
        if (kind == KindOrbBlue) v = jump * 0.8f;  // ORB_BLUE; botFlip() applies the 0.5 flip keep below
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
        if (k >= KindSpeed0 && k <= KindSpeed4) s.speed = k - KindSpeed0;
        // mirror portals reverse the direction of travel (right <-> left); the engine
        // mirrors the object positions at runtime, so the planner just tracks the flag
        // and moves in the opposite x direction (botBuildWorld is refreshed on change)
        if (k == KindMirrorInverse) s.left = true;
        if (k == KindMirrorNormal) s.left = false;
        if (k >= KindCube && k <= KindWave) {
            int mode = k - KindCube;  // same order as BotMode
            if (s.mode != mode) {
                s.mode = mode;
                s.vy *= 0.5f;
            }
            if (mode == ModeCube) {
                s.floor = 90.f;
                s.ceil = 100000.f;
            } else {
                band(s, b);  // a later portal moves the band, even in the same mode
            }
        }
    }

    // advance one step; false means death
    bool move(BotState& s, bool hold, bool prevHold, float margin) const {
        bool click = hold && !prevHold;
        if (click) {  // a click on an orb goes to the orb
            int orb = orbAt(s);
            if (orb >= 0) {
                s.orb = orb;
                takeOrb(s, boxes[orb].kind);
                click = false;
            }
        }
        float const half = botHalf(s);
        float const dx = (s.left ? -phys.vx[s.speed] : phys.vx[s.speed]);
        float up = s.flipped ? -1.f : 1.f;
        bool const wave = s.mode == ModeWave;

        if (wave) {  // straight 45 degree lines, steeper when mini
            s.vy = (hold ? up : -up) * dx * (s.mini ? 2.f : 1.f) / phys.k;
        } else {
            float vy = s.vy * up;  // positive: away from the player's floor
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
                if (s.ground && click) {  // leave the surface and switch gravity
                    // Real ball flip (updateJump): set y_vel = yStart, then flipGravity
                    // keeps 0.5 (GRAVITY_FLIP_KEEP) and BALL_SWITCH_KEEP keeps 0.6, so the
                    // final velocity is yStart * 0.3. botFlip() below applies the 0.5, so
                    // store the pre-flip value (yStart * 0.6) here; the old array was the
                    // final value and got halved again -> the bot modelled the ball arc at
                    // half speed, which is why Cycles' ball section (36-54%) was unwinnable.
                    static float const flick[5] = {6.372f, 6.708f, 6.852f, 6.738f, 6.738f};
                    s.vy = flick[s.speed] * up * (s.mini ? 0.8f : 1.f);
                    botFlip(s);
                    up = -up;
                    vy = s.vy * up;
                }
                vy = std::max(vy - phys.g * phys.ball, -15.f);
            } else {  // UFO: each click is a hop
                if (click) vy = s.mini ? 6.f : 7.f;
                vy = std::max(vy - phys.g * phys.ufo, -6.4f);
            }
            s.vy = vy * up;
        }
        s.x += dx;
        s.y += s.vy * phys.k;
        s.ground = false;

        // the level's ground, or the band's floor and ceiling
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
        // upside-down cube with no block above: it is flying out of the level
        if (s.mode == ModeCube && s.flipped && s.y > std::max(450.f, topNear(s.x, s.left) + 120.f)) {
            return false;
        }

        bool const flyer = botFlies(s.mode);
        float const snap = flyer ? std::clamp(6.f - margin * 0.5f, 4.f, 6.f)
                                 : std::clamp(10.f - margin, 4.f, 10.f);
        float const inner = 4.5f + margin * 0.5f;
        float const wide = half + margin;  // extra room around spikes
        auto const& list = boxesAt(s.x);

        // Pass 1: pads and portals first (prevents false side-crashes on the block holding a pad)
        bool hitPad = false;
        for (int i : list) {
            BotBox const& b = boxes[i];
            if (!touches(b, s.x, s.y, half)) continue;
            if (isPad(b.kind)) {
                if (i > s.pad) {  // each pad fires once
                    s.pad = i;
                    takePad(s, b.kind);
                    hitPad = true;
                }
            } else if (b.kind >= KindCube) {
                enterPortal(s, b);
            }
        }

        // Pass 2: solid blocks
        for (int i : list) {
            BotBox const& b = boxes[i];
            if (b.kind != KindSolid || !touches(b, s.x, s.y, half)) continue;
            if (wave) return false;  // the wave dies on any block
            float d = s.flipped ? -1.f : 1.f;
            float y = s.y * d, rise = s.vy * d;
            float lo = s.flipped ? -b.y1 : b.y0;
            float hi = s.flipped ? -b.y0 : b.y1;
            // ignore the host block right underneath/above a pad that just fired (even blue gravity pads)
            if (hitPad && (s.y >= b.y1 - 2.f || s.y <= b.y0 + 2.f || y - half >= hi - snap - 2.f)) {
                continue;
            }
            if (rise <= 0.f && y - half >= hi - snap) {
                s.y = (hi + half) * d;  // land on it
                s.vy = 0.f;
                s.ground = true;
            } else if (flyer && rise >= 0.f && y + half <= lo + snap) {
                s.y = (lo - half) * d;  // ship and UFO slide along it
                s.vy = 0.f;
            } else if (s.x + inner > b.x0 && s.x - inner < b.x1 &&
                       s.y + inner > b.y0 && s.y - inner < b.y1) {
                return false;  // crashed into the side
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

    // add slight clearance near recent deaths, but stop inflating if stuck there repeatedly
    float marginAt(float x, float base) const {
        if (base <= 0.f) return base;
        int hits = 0;
        for (float d : deaths) {
            if (x > d - 90.f && x < d + 20.f) hits++;
        }
        if (hits >= 1 && hits < 3) return base + 1.f;
        return base;
    }

    // middle of the open space ahead, closest to the current height
    float gapTarget(BotState const& s) const {
        float target = s.y;
        if (gapAhead(s, 260.f, target)) return target;
        gapAhead(s, 100.f, target);
        return target;
    }

    bool gapAhead(BotState const& s, float range, float& out) const {
        float x = s.x, half = botHalf(s);
        // look ahead in the direction of travel (mirror portals travel leftward)
        float lo = s.left ? x - range : x - 15.f;
        float hi = s.left ? x + 15.f : x + range;
        std::pair<float, float> walls[96];
        int count = 0;
        int firstColumn = column(lo);
        int lastColumn = std::min(column(hi), static_cast<int>(columns.size()) - 1);
        for (int c = firstColumn; c <= lastColumn; c++) {
            for (int i : columns[c]) {
                BotBox const& b = boxes[i];
                if (b.kind > KindHazard || std::max(column(b.x0 - 45.f), firstColumn) != c) continue;
                if (b.x1 <= lo || b.x0 >= hi || count == 96) continue;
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

    // ---- states already proven deadly ----
    void forgetDead() { stamp++; used = 0; }

    static uint64_t key(int depth, BotState const& s, bool prev) {
        auto q = [](float v) { return static_cast<uint64_t>(std::lround(v) + 32768) & 0xFFFF; };
        bool fine = s.mode == ModeCube || s.mode == ModeBall;
        uint64_t flags = (s.ground ? 1u : 0u) | (prev ? 2u : 0u) | (s.flipped ? 4u : 0u) |
                         (s.mini ? 8u : 0u) | (s.left ? 32u : 0u) |
                         (static_cast<uint64_t>(s.mode) << 4) |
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

    // ---- search ----
    static void choose(Node& n, bool first) {
        n.option[0] = first;
        n.option[1] = !first;
        n.count = 2;
    }

    void push(BotState const& s, bool prev, int from, int style) {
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
            // holding cannot fire an orb in GD: release cleanly instead of wasting a dead branch
            if (prev) {
                n.option[0] = 0;
                n.count = 1;
            } else {
                bool first = random ? (rng() % 2 == 0) : true;
                choose(n, first);
            }
        } else if (s.ground) {
            // holding cannot trigger a Ball flip in GD: release cleanly first
            if (s.mode == ModeBall && prev) {
                n.option[0] = 0;
                n.count = 1;
            } else {
                bool atPillarEdge = s.mode == ModeCube &&
                                    !hasFloorUnder(s, s.x + (s.left ? -(botHalf(s) + 10.f)
                                                                    : (botHalf(s) + 10.f)));
                bool first = atPillarEdge || style == StyleEarly;
                if (random) first = rng() % 2 == 0;
                choose(n, first);
            }
        }
        stack.push_back(n);
    }

    void copyPath(BotPlan& out) const {
        out.hold.clear();
        out.state.clear();
        for (size_t i = 0; i + 1 < stack.size(); i++) {
            out.hold.push_back(stack[i].option[stack[i].next - 1]);
            out.state.push_back(stack[i].s);
        }
    }

    bool search(BotState const& start, bool startHold, int from, int style, float margin,
                int budget, BotPlan& out) {
        stack.clear();
        out.hold.clear();
        out.state.clear();
        push(start, startHold, from, style);
        size_t deepest = 1;
        bool unsaved = false;
        while (!stack.empty() && budget > 0) {
            int depth = from + static_cast<int>(stack.size()) - 1;
            Node& n = stack.back();
            if (depth >= HORIZON && (n.s.ground || botFlies(n.s.mode) || depth >= 2 * HORIZON)) {
                copyPath(out);
                return true;
            }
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
            BotState s = n.s;
            budget--;
            if (!move(s, hold, n.prev, marginAt(s.x, margin))) continue;
            if (isDead(key(depth + 1, s, hold))) continue;
            push(s, hold, from, style);
            if (stack.size() > deepest) {
                deepest = stack.size();
                unsaved = true;
            }
        }
        if (unsaved) copyPath(out);
        return false;
    }

    // move the next ground jump/ball flip to the middle of its safe window (orbs & cliff edges stay put)
    void centerClick(BotPlan& plan, bool holding, float margin) {
        int size = static_cast<int>(plan.hold.size());
        auto held = [&](int t) { return t > 0 ? plan.hold[t - 1] != 0 : holding; };
        int j = 0;
        while (j < size && !(plan.hold[j] && !held(j))) j++;
        if (j >= size || !plan.state[j].ground || orbAt(plan.state[j]) >= 0) return;

        // keep cube jumps at the edge of a raised pillar right at the edge
        if (plan.state[j].mode == ModeCube &&
            !hasFloorUnder(plan.state[j],
                           plan.state[j].x + (plan.state[j].left ? -(botHalf(plan.state[j]) + 10.f)
                                                                 : (botHalf(plan.state[j]) + 10.f)))) {
            return;
        }

        // do not shift a ground click if the plan clicks an orb shortly after
        for (int n = j + 1; n < size && n <= j + 36; n++) {
            if (orbAt(plan.state[n]) >= 0 && plan.hold[n]) return;
        }

        BotPlan tail;
        auto clickAt = [&](int t) {
            BotState s = plan.state[t];
            if (held(t) || !s.ground || orbAt(s) >= 0) return false;
            return move(s, true, false, marginAt(s.x, margin)) &&
                   search(s, true, t + 1, StyleLate, margin, 3000, tail);
        };
        int early = j;
        while (early >= 4 && early > j - 40 && clickAt(early - 4)) early -= 4;
        int mid = (early + j) / 2;
        if (mid == j || !clickAt(mid)) return;

        plan.hold.resize(mid);
        plan.hold.push_back(1);
        plan.hold.insert(plan.hold.end(), tail.hold.begin(), tail.hold.end());
        plan.state.resize(mid + 1);
        plan.state.insert(plan.state.end(), tail.state.begin(), tail.state.end());
    }

    BotPlan make(BotState const& start, bool holding, int style) {
        BotPlan best;
        // tighter starting margins avoid wasting budget rejecting valid jumps/gaps
        for (float margin : {3.5f, 1.5f, 0.f, -1.5f}) {
            forgetDead();
            BotPlan plan;
            int budget = botFlies(start.mode) ? 22000 : 16000;
            if (search(start, holding, 0, style, margin, budget, plan)) {
                if (style == StyleLate && (start.mode == ModeCube || start.mode == ModeBall)) {
                    centerClick(plan, holding, margin);
                }
                best = std::move(plan);
                break;
            }
            if (plan.hold.size() > best.hold.size()) best = std::move(plan);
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

    void plan() {
        cut = styleEnd = 0;
        style = StyleLate;
        if (solved || bestTick <= 0) return;
        static int const back[] = {96, 160, 96, 160, 240, 240, 384, 384, 576, 576, 864, 1200};
        cut = std::max(0, bestTick - back[fails % 12] * unit);
        if (fails > 0) style = fails % 3 == 1 ? StyleEarly : StyleRandom;
        styleEnd = bestTick + 60 * unit;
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
    if (is(GameObjectType::InverseMirrorPortal)) return KindMirrorInverse;
    if (is(GameObjectType::NormalMirrorPortal)) return KindMirrorNormal;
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

        int usedOrb = -1;
        std::array<int, 8> usedOrbs{{-1, -1, -1, -1, -1, -1, -1, -1}};
        size_t usedOrbWrite = 0;
        int portal = -1;
        int restSteps = 0;
        bool built = false;
        bool holding = false;
        bool practice = false;
        int lastTick = -1;
        int startTick = -1;
        int guessHold = 0;
        int cooldown = 0;
        int noise = 0;
        bool measured = false, lastAir = false, lastFlipped = false, lastLeft = false;
        int lastMode = 0, lastSpeed = 1;
        float lastX = 0.f, lastY = 0.f, lastVy = 0.f;
        CCDrawNode* path = nullptr;
    };

    void markOrbUsed(int orb) {
        m_fields->usedOrb = orb;
        m_fields->usedOrbs[m_fields->usedOrbWrite % m_fields->usedOrbs.size()] = orb;
        m_fields->usedOrbWrite++;
    }

    bool wasOrbUsed(int orb) {
        for (int id : m_fields->usedOrbs) {
            if (id == orb) return true;
        }
        return false;
    }

    int freshOrbAt(BotState const& s, float extra = 0.f) {
        float half = botHalf(s) + extra;
        for (int i : g_planner.boxesAt(s.x)) {
            if (isOrbKind(g_planner.boxes[i].kind) && !this->wasOrbUsed(i) &&
                BotPlanner::touches(g_planner.boxes[i], s.x, s.y, half)) {
                return i;
            }
        }
        return -1;
    }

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
        setGameSpeed(learning && tick + 120 < g_learner.cut ? 4.f : 1.f);

        if (!m_fields->built) this->botBuildWorld();
        this->botMeasure(p);
        // botMeasure may have flagged a mirror-direction change; rebuild against the
        // engine's mirrored object positions before planning/deciding this tick
        if (!m_fields->built) this->botBuildWorld();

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
        bool left = p->m_isGoingLeft;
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
        // auto-learn band edges for flyers AND Ball (botLearnBand ignores solid blocks)
        bool resting = m_fields->measured && (botFlies(mode) || mode == ModeBall) &&
                       mode == m_fields->lastMode &&
                       std::abs(y - m_fields->lastY) < 0.01f && std::abs(vy) < 0.01f;
        m_fields->restSteps = resting ? m_fields->restSteps + 1 : 0;
        if (m_fields->restSteps == 3) this->botLearnBand(x, y, 15.f * size);

        // a mirror portal flipped the travel direction: the engine mirrors the object
        // positions at runtime, so drop the cached world and rebuild it against the
        // current (mirrored) layout before the next plan
        if (left != m_fields->lastLeft) {
            m_fields->lastLeft = left;
            m_fields->built = false;
        }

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
        now.left = p->m_isGoingLeft;
        now.mini = p->m_vehicleSize < 1.f;
        now.mode = botModeOf(p);
        now.speed = botSpeed(p);
        now.orb = m_fields->usedOrb;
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

    static bool botOff(BotPlan const& plan, int i, BotState const& now) {
        float dy = 1e9f, dv = 1e9f;
        for (int n = std::max(0, i - 1); n <= i + 1 && n < static_cast<int>(plan.state.size()); n++) {
            dy = std::min(dy, std::abs(now.y - plan.state[n].y));
            dv = std::min(dv, std::abs(now.vy - plan.state[n].vy));
        }
        return dy > 2.f || dv > 1.5f;
    }

    bool orbActuallyFired(BotState const& now) {
        if (m_fields->pendingOrb < 0) return false;
        if (now.flipped != m_fields->pendingOrbFlipped) return true;
        float up = now.flipped ? -1.f : 1.f;
        float dv = (now.vy - m_fields->pendingOrbVy) * up;
        return dv > 4.f;
    }

    bool botFollow(PlayerObject* p, int style) {
        BotState now = this->botRealState(p);
        BotPlan& plan = m_fields->plan;
        int call = m_fields->calls;
        int size = static_cast<int>(plan.hold.size());
        float reach = g_planner.phys.vx[now.speed] * 0.5f;
        bool flyHold = now.mode == ModeShip || now.mode == ModeWave;

        // 1) Check if a pending orb press was actually accepted by the real game
        if (m_fields->pendingOrb >= 0 && !flyHold) {
            if (m_fields->pendingOrb >= static_cast<int>(g_planner.boxes.size())) {
                m_fields->pendingOrb = -1;
                m_fields->pendingOrbTicks = 0;
            } else if (this->orbActuallyFired(now)) {
                this->markOrbUsed(m_fields->pendingOrb);
                m_fields->pendingOrb = -1;
                m_fields->pendingOrbTicks = 0;
                m_fields->jumpHold = 0;
                m_fields->releaseNext = true;
                return true;
            } else if (BotPlanner::touches(g_planner.boxes[m_fields->pendingOrb],
                                           now.x, now.y, botHalf(now) + 4.f)) {
                m_fields->pendingOrbTicks++;
                if (m_fields->pendingOrbTicks >= 4 && m_fields->pendingOrbTicks % 2 == 0) {
                    return false;
                }
                return true;
            } else {
                m_fields->pendingOrb = -1;
                m_fields->pendingOrbTicks = 0;
            }
        }

        if (m_fields->releaseNext) {
            m_fields->releaseNext = false;
            return false;
        }

        // 2) Match current player X to the plan
        int i = std::max(m_fields->lastStep, 0);
        if (now.left) {
            while (i + 1 < size && plan.state[i + 1].x >= now.x - reach) i++;
        } else {
            while (i + 1 < size && plan.state[i + 1].x <= now.x + reach) i++;
        }

        bool fresh = call == m_fields->lastPlanCall + 1;
        int age = call - m_fields->madeCall;
        bool usedUp = size == 0 || (now.left ? now.x < plan.state[size - 1].x - reach
                                             : now.x > plan.state[size - 1].x + reach);
        bool stale = !fresh || (size > 0 && (now.left ? now.x > plan.state[0].x + 5.f
                                                      : now.x < plan.state[0].x - 5.f));
        if (!stale) {
            if (usedUp) {
                stale = age >= 4;
            } else {
                BotState const& expect = plan.state[i];
                bool changed = expect.mode != now.mode || expect.flipped != now.flipped ||
                               expect.mini != now.mini || expect.speed != now.speed ||
                               expect.left != now.left ||
                               (now.mode != ModeCube && std::abs(expect.ceil - now.ceil) > 1.f);
                bool off = botOff(plan, i, now);
                bool clickSoon = false;
                for (int n = i; n < i + 24 && n < size; n++) clickSoon = clickSoon || plan.hold[n];
                bool lookFurther = i > BotPlanner::HORIZON / 3 && (botFlies(now.mode) || !clickSoon);
                bool urgent = changed || (off && now.ground && !botFlies(now.mode));
                stale = urgent ? age >= 4 : (off || lookFurther) && age >= m_fields->wait;
            }
        }
        if (stale) {
            auto begin = std::chrono::steady_clock::now();
            plan = g_planner.make(now, m_fields->holding, style);
            float ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            m_fields->wait = std::clamp(static_cast<int>(ms * 8.f), 10, 50);
            m_fields->madeCall = call;
            m_fields->lastStep = -1;
            m_fields->skipUntil = -1;
            size = static_cast<int>(plan.hold.size());
            usedUp = size == 0;
            i = 0;
            this->botDrawPlan();
        }
        m_fields->lastPlanCall = call;

        // 3) Read planned input for this step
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

        int orb = this->freshOrbAt(now, 2.f);

        if (!flyHold && orb >= 0 && !now.ground && !usedUp) {
            bool planClicksOrb = want;
            for (int n = i; n < i + 12 && n < size; n++) {
                if (plan.hold[n]) {
                    planClicksOrb = true;
                    break;
                }
            }
            if (planClicksOrb) {
                if (m_fields->holding) {
                    m_fields->jumpHold = 0;
                    m_fields->clickNext = true;
                    return false;
                }
                m_fields->pendingOrb = orb;
                m_fields->pendingOrbTicks = 0;
                m_fields->pendingOrbVy = now.vy;
                m_fields->pendingOrbFlipped = now.flipped;
                m_fields->jumpHold = 0;
                m_fields->skipUntil = i + 6;
                return true;
            }
        }

        if (m_fields->clickNext) {
            m_fields->clickNext = false;
            want = true;
        } else if (want && newClick && m_fields->holding && !flyHold) {
            m_fields->clickNext = true;
            m_fields->jumpHold = 0;
            return false;
        }

        // keep ground jumps/flips pressed briefly, then ALWAYS release cleanly in mid-air
        if (flyHold || now.mode == ModeUfo) {
            m_fields->jumpHold = 0;
        } else if (now.mode == ModeBall) {
            // In Ball mode, `rise` is negative right after flipping; release the instant it leaves the surface
            if (want && orb < 0 && now.ground) m_fields->jumpHold = 2;
            if (m_fields->jumpHold > 0) {
                m_fields->jumpHold--;
                if (!now.ground) {
                    m_fields->jumpHold = 0;
                    if (orb < 0) want = false;
                } else {
                    want = true;
                }
            }
        } else {
            if (want && orb < 0) m_fields->jumpHold = 3;
            if (m_fields->jumpHold > 0) {
                m_fields->jumpHold--;
                float rise = now.vy * (now.flipped ? -1.f : 1.f);
                if (!now.ground && rise > 3.5f) {
                    m_fields->jumpHold = 0;
                    if (orb < 0) want = false;
                } else {
                    want = true;
                }
            }
        }

        if (!flyHold && m_fields->holding && this->freshOrbAt(now, 8.f) >= 0 && orb < 0) {
            m_fields->jumpHold = 0;
            return false;
        }

        if (want && !m_fields->holding && orb >= 0 && !flyHold) {
            m_fields->pendingOrb = orb;
            m_fields->pendingOrbTicks = 0;
            m_fields->pendingOrbVy = now.vy;
            m_fields->pendingOrbFlipped = now.flipped;
            m_fields->skipUntil = std::max(m_fields->skipUntil, i + 4);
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
        float half = botHalf(now);
        float front = now.x + (now.left ? -half : half);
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
            for (float probe : {front + (now.left ? -10.f : 10.f), front + (now.left ? -55.f : 55.f)}) {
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
        if (m_fields->path) m_fields->path->clear();
        m_fields->calls = 0;
        m_fields->lastPlanCall = -10;
        m_fields->lastStep = -1;
        m_fields->jumpHold = 0;
        m_fields->skipUntil = -1;
        m_fields->clickNext = false;
        m_fields->releaseNext = false;
        m_fields->pendingOrb = -1;
        m_fields->pendingOrbTicks = 0;
        m_fields->pendingOrbVy = 0.f;
        m_fields->pendingOrbFlipped = false;
        m_fields->usedOrb = -1;
        m_fields->usedOrbs.fill(-1);
        m_fields->usedOrbWrite = 0;
        m_fields->portal = -1;
        m_fields->restSteps = 0;
        m_fields->built = false;
        m_fields->measured = false;
        m_fields->lastLeft = false;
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
