// Auto play for Geometry Dash (Geode). Built around Stereo Madness.
//
// 1) Simple rules make a first guess (when to jump or fly).
// 2) A learner fixes every death: it replays the inputs that worked,
//    changes a few right before the death, and tries again.
//    The real game is the judge, so timings do not have to be guessed.
//
// Learning needs NORMAL mode with Auto-Retry ON.
#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace geode::prelude;

// ===================== LEARNER (plain C++) =====================
// It only knows ticks (physics steps) and button flips.
struct Learner {
    std::vector<int> best;   // ticks where the button flips, furthest try
    std::vector<int> run;    // same, for the try being played now
    std::vector<int> noise;  // random flips, used when stuck
    int bestTick = 0;        // how far the furthest try got
    int fails = 0;           // tries since the last record
    int tries = 0;
    float bestPercent = 0.f;
    bool bestFlying = false;
    bool solved = false;
    bool held = false;
    // change under test: replay `best` until `cut`, release for `off`
    // ticks, hold for `on` ticks, then the rules take over
    int cut = 0, off = 0, on = 0, noiseEnd = 0;
    std::mt19937 rng{std::random_device{}()};

    struct Edit { int cut, off, on; };

    static bool heldAt(std::vector<int> const& flips, int tick) {
        auto n = std::upper_bound(flips.begin(), flips.end(), tick) - flips.begin();
        return n % 2 == 1;
    }

    // once per physics tick; guess() is what the rules would do
    template <class Guess>
    bool step(int tick, Guess&& guess) {
        bool want;
        if (solved || tick < cut) want = heldAt(best, tick);
        else if (tick < cut + off) want = false;
        else if (tick < cut + off + on) want = true;
        else if (tick < noiseEnd) want = heldAt(noise, tick);
        else want = guess();
        if (want != held) {
            run.push_back(tick);
            held = want;
        }
        return want;
    }

    // drop the try being played, keep the plan
    void restart() {
        run.clear();
        held = false;
    }

    // the try ended in a death at `tick`
    void finish(int tick, bool flying) {
        tries++;
        // dying inside the replayed part means the old path drifted
        bool drifted = tick < cut - 1 || (solved && tick < bestTick);
        if (drifted || tick > bestTick + 2) {
            best = run;
            bestTick = tick;
            bestFlying = flying;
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

    // targeted changes near the last death, most likely first
    std::vector<Edit> edits() const {
        std::vector<Edit> list;
        auto add = [&](int c, int release, int hold) {
            if (c >= 0 && c < bestTick) list.push_back({c, release, hold});
        };
        if (bestFlying) {
            // ship: dip or climb for a while, further back each time
            for (int back : {24, 40, 60, 90, 130, 180, 250}) {
                for (int len : {12, 28, 56}) {
                    add(bestTick - back, len, 0);
                    add(bestTick - back, 0, len);
                }
            }
        } else {
            // missed jump: add one before the death
            for (int back : {18, 28, 12, 38, 52, 70}) add(bestTick - back - 1, 1, 8);
            // early or late jump: move or remove the last three presses
            int presses = (static_cast<int>(best.size()) + 1) / 2;
            for (int k = presses - 1; k >= 0 && k >= presses - 3; k--) {
                int t = best[k * 2];
                for (int d : {8, 16, 28}) {
                    add(t - d - 1, 1, 8);  // jump earlier
                    add(t, d, 8);          // jump later
                }
                add(t, 45, 0);             // skip this jump
            }
        }
        return list;
    }

    int pick(int low, int high) {
        return low + static_cast<int>(rng() % static_cast<unsigned>(high - low + 1));
    }

    // still stuck: random presses, reaching further back over time
    void randomise(int n) {
        int window = 80 * (1 + (n / 20) % 12);
        cut = std::max(0, bestTick - pick(1, window));
        noiseEnd = pick(cut + 20, std::max(cut + 40, bestTick + 60));
        bool pressing = true;
        for (int t = cut + pick(0, bestFlying ? 40 : 90); t < noiseEnd; pressing = !pressing) {
            noise.push_back(t);
            if (pressing) t += pick(4, bestFlying ? 48 : 12);
            else t += pick(6, bestFlying ? 48 : 90);
        }
    }

    void plan() {
        cut = off = on = noiseEnd = 0;
        noise.clear();
        if (solved || bestTick <= 0) return;
        auto list = edits();
        int count = static_cast<int>(list.size());
        if (fails < count) {
            cut = list[fails].cut;
            off = list[fails].off;
            on = list[fails].on;
        } else {
            randomise(fails - count);
        }
    }

    std::string save() const {
        std::ostringstream out;
        out << bestTick << ' ' << bestFlying << ' ' << solved << ' '
            << tries << ' ' << bestPercent;
        for (int f : best) out << ' ' << f;
        return out.str();
    }

    void load(std::string const& text) {
        std::istringstream in(text);
        best.clear();
        bestTick = fails = tries = 0;
        bestPercent = 0.f;
        bestFlying = solved = false;
        if (in >> bestTick >> bestFlying >> solved >> tries >> bestPercent) {
            for (int f; in >> f;) best.push_back(f);
        }
        plan();
        restart();
    }
};
// =================== LEARNER END ===================

static constexpr float TICK_RATE   = 240.f;  // physics steps per second
static constexpr float LEARN_SPEED = 4.f;    // game speed while learning
// only used by the first guess
static constexpr float CUBE_AIR    = 0.43f;  // cube jump duration, seconds
static constexpr float BLOCK_LEAD  = 0.38f;  // fraction of jump length
static constexpr float FLY_PREDICT = 0.12f;  // ship look-ahead, seconds

static Learner g_learner;
static bool g_enabled = true;
static bool g_botInput = false;  // the bot is pressing right now
static bool g_died = false;      // this try ended in a death
static bool g_skipTry = false;   // do not learn from this try

static std::string saveKey(GJGameLevel* level) {
    return "path-" + std::to_string(level->m_levelID.value());
}

static void setGameSpeed(float speed) {
    CCDirector::sharedDirector()->getScheduler()->setTimeScale(speed);
}

static bool isSolid(GameObject* o) {
    return o->m_objectType == GameObjectType::Solid ||
           o->m_objectType == GameObjectType::Slope;
}

static bool isHazard(GameObject* o) {
    return o->m_objectType == GameObjectType::Hazard ||
           o->m_objectType == GameObjectType::AnimatedHazard;
}

static bool isOrb(GameObject* o) {
    auto t = o->m_objectType;
    return t == GameObjectType::YellowJumpRing || t == GameObjectType::PinkJumpRing ||
           t == GameObjectType::RedJumpRing || t == GameObjectType::GravityRing ||
           t == GameObjectType::GreenRing;
}

// horizontal speed in units per second
static float speedOf(PlayerObject* p) {
    float s = p->m_playerSpeed;
    if (s < 0.8f) return 251.16f;
    if (s < 1.0f) return 311.58f;
    if (s < 1.2f) return 387.42f;
    if (s < 1.4f) return 468.f;
    return 576.f;
}

class $modify(AutoBot, GJBaseGameLayer) {
public:
    struct Fields {
        std::vector<GameObject*> objects;  // sorted by x
        GameObject* lastOrb = nullptr;
        bool holding = false;
        bool wasFlying = false;
        bool endFlying = false;
        int lastTick = -1;
        int startTick = -1;
        int guessHold = 0;
        int cooldown = 0;
        float lastY = 0.f;
        float flyFloor = 90.f;
    };

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) this->botTick();
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    // ignore finger taps while the bot is driving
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
        if (!pl || static_cast<GJBaseGameLayer*>(pl) != this) return;  // editor

        bool practice = pl->m_isPracticeMode;
        setGameSpeed(g_enabled && !practice && !g_learner.solved ? LEARN_SPEED : 1.f);

        auto p = m_player1;
        if (!g_enabled || !p) {
            this->botHold(false);
            g_skipTry = true;
            return;
        }
        if (p->m_isDead) g_died = true;
        if (g_died) return;

        // ticks are counted from the start of each try
        int progress = static_cast<int>(m_gameState.m_currentProgress);
        if (m_fields->startTick < 0) m_fields->startTick = progress;
        int tick = progress - m_fields->startTick;
        if (tick == m_fields->lastTick) return;
        m_fields->lastTick = tick;

        float y = p->getPositionY();
        float vy = (y - m_fields->lastY) * TICK_RATE;
        m_fields->lastY = y;
        if (std::abs(vy) > 1500.f) vy = 0.f;

        bool flying = p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing;
        if (flying && !m_fields->wasFlying) m_fields->flyFloor = std::max(90.f, y - 150.f);
        m_fields->wasFlying = flying;
        m_fields->endFlying = p->m_isShip || p->m_isDart;

        if (m_fields->objects.empty()) this->botBuildCache();

        auto guess = [&] { return this->botGuess(p, vy); };
        this->botHold(practice ? guess() : g_learner.step(tick, guess));
    }

    // called right before the level restarts
    void botEndAttempt() {
        auto pl = PlayLayer::get();
        this->botHold(false);
        if (g_died && !g_skipTry && g_enabled && pl && !pl->m_isPracticeMode &&
            m_fields->lastTick > 0) {
            g_learner.finish(m_fields->lastTick, m_fields->endFlying);
            Mod::get()->setSavedValue<std::string>(saveKey(pl->m_level), g_learner.save());
        } else {
            g_learner.restart();  // manual restart: nothing learned or lost
        }
        g_died = true;  // stay idle until the restart is done
    }

    // called right after the level restarts
    void botStartAttempt() {
        g_died = false;
        g_skipTry = false;
        m_fields->objects.clear();
        m_fields->lastOrb = nullptr;
        m_fields->wasFlying = false;
        m_fields->lastTick = -1;
        m_fields->startTick = -1;
        m_fields->guessHold = 0;
        m_fields->cooldown = 0;
        if (m_player1) m_fields->lastY = m_player1->getPositionY();
    }

    void botWin() {
        g_learner.win(m_fields->lastTick);
    }

    void botBuildCache() {
        auto& list = m_fields->objects;
        for (auto* o : CCArrayExt<GameObject*>(m_objects)) {
            if (o && (isSolid(o) || isHazard(o) || isOrb(o))) list.push_back(o);
        }
        std::sort(list.begin(), list.end(), [](GameObject* a, GameObject* b) {
            return a->getPositionX() < b->getPositionX();
        });
    }

    // objects between x - 90 and x + range
    std::vector<GameObject*> botNearby(float x, float range) {
        auto& list = m_fields->objects;
        auto it = std::lower_bound(list.begin(), list.end(), x - 90.f,
            [](GameObject* o, float v) { return o->getPositionX() < v; });
        std::vector<GameObject*> out;
        for (; it != list.end() && (*it)->getPositionX() <= x + range; ++it) {
            out.push_back(*it);
        }
        return out;
    }

    // ---------- first guess: rules; the learner fixes the rest ----------
    bool botGuess(PlayerObject* p, float vy) {
        float x = p->getPositionX();
        float y = p->getPositionY();
        float size = 30.f * p->m_vehicleSize;

        CCRect me(x - size / 2, y - size / 2, size, size);
        for (auto* o : this->botNearby(x, 60.f)) {
            if (!isOrb(o) || o == m_fields->lastOrb) continue;
            if (!me.intersectsRect(o->getObjectRect())) continue;
            if (m_fields->holding) return false;  // release, then press
            m_fields->lastOrb = o;
            return true;
        }

        if (p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing) {
            return this->botFlyGuess(p, x, y, vy);
        }
        return this->botGroundGuess(p, x, y);
    }

    // cube, robot, ball, spider
    bool botGroundGuess(PlayerObject* p, float x, float y) {
        if (m_fields->guessHold > 0) {  // robot holds for height
            m_fields->guessHold--;
            return true;
        }
        if (!p->m_isOnGround) return false;

        float half = 15.f * p->m_vehicleSize;
        float speed = speedOf(p);
        float jumpLen = speed * CUBE_AIR * (p->m_vehicleSize < 1.f ? 0.8f : 1.f);
        float dir = p->m_isUpsideDown ? -1.f : 1.f;

        // "height" is measured away from the surface the player runs on
        float bottom = y * dir - half;
        float top = y * dir + half;
        float front = x + half;

        bool blockAhead = false;
        bool onBlock = false;
        float edge = 0.f;
        std::vector<std::pair<float, float>> spikes;
        auto around = this->botNearby(x, jumpLen + 120.f);

        for (auto* o : around) {
            if (isOrb(o)) continue;
            CCRect r = o->getObjectRect();
            float lo = dir > 0 ? r.getMinY() : -r.getMaxY();
            float hi = dir > 0 ? r.getMaxY() : -r.getMinY();

            if (isHazard(o)) {
                if (r.getMaxX() > x - half && hi > bottom + 1.f && lo < top + 15.f) {
                    spikes.push_back({r.getMinX(), r.getMaxX()});
                }
                continue;
            }
            float gap = r.getMinX() - front;
            if (hi > bottom + 4.f && lo < top &&
                gap > -2.f && gap <= speed * CUBE_AIR * BLOCK_LEAD) {
                blockAhead = true;
            }
            if (std::abs(hi - bottom) <= 3.f) {  // the platform we stand on
                if (!onBlock && r.getMaxX() > x - half && r.getMinX() < front) {
                    onBlock = true;
                    edge = r.getMaxX();
                } else if (onBlock && r.getMinX() <= edge + 2.f) {
                    edge = std::max(edge, r.getMaxX());
                }
            }
        }

        bool spikeNow = false;
        if (!spikes.empty()) {
            std::sort(spikes.begin(), spikes.end());
            float start = spikes.front().first;
            float end = spikes.front().second;
            for (auto& s : spikes) {
                if (s.first - end > 24.f) break;  // next group
                end = std::max(end, s.second);
            }
            if (p->m_isBall || p->m_isSpider) {
                spikeNow = start - front <= speed * 0.12f;
            } else {
                // center the jump over the whole group
                spikeNow = (start + end) / 2.f - x <= jumpLen / 2.f;
            }
        }

        // end of a platform with spikes below or a higher block ahead
        if (onBlock && edge - x <= 10.f && !p->m_isBall && !p->m_isSpider) {
            for (auto* o : around) {
                if (isOrb(o)) continue;
                CCRect r = o->getObjectRect();
                if (r.getMaxX() <= edge || r.getMinX() > edge + 110.f) continue;
                float hi = dir > 0 ? r.getMaxY() : -r.getMinY();
                bool pit = isHazard(o) && hi < bottom;
                bool stepUp = isSolid(o) && r.getMinX() > edge + 2.f &&
                              hi > bottom + 4.f && hi <= bottom + 45.f;
                if (pit || stepUp) blockAhead = true;
            }
        }

        if (!spikeNow && !blockAhead) return false;
        if (p->m_isRobot) m_fields->guessHold = blockAhead ? 50 : 36;
        return true;
    }

    // middle of the open space ahead, closest to the player
    float botFindGap(float x, float y, float half, float range) {
        float floor = m_fields->flyFloor;
        float ceil = floor + 300.f;
        std::vector<std::pair<float, float>> walls;

        for (auto* o : this->botNearby(x, range)) {
            if (isOrb(o)) continue;
            CCRect r = o->getObjectRect();
            if (r.getMaxX() < x - half) continue;
            walls.push_back({r.getMinY() - half - 3.f, r.getMaxY() + half + 3.f});
        }
        std::sort(walls.begin(), walls.end());

        float best = y;
        float bestCost = 1e9f;
        float cursor = floor + half;
        auto consider = [&](float lo, float hi) {
            if (hi - lo < 1.f) return;
            float margin = std::min(12.f, (hi - lo) / 2.f);
            float target = std::clamp(y, lo + margin, hi - margin);
            float cost = std::abs(target - y) - std::min(hi - lo, 90.f) * 0.3f;
            if (cost < bestCost) {
                bestCost = cost;
                best = target;
            }
        };
        for (auto& w : walls) {
            consider(cursor, std::min(w.first, ceil - half));
            cursor = std::max(cursor, w.second);
        }
        consider(cursor, ceil - half);
        return best;
    }

    // ship, UFO, wave, swing
    bool botFlyGuess(PlayerObject* p, float x, float y, float vy) {
        float half = (p->m_isDart ? 5.f : 15.f) * p->m_vehicleSize;
        float speed = speedOf(p);
        float target = this->botFindGap(x, y, half, speed * (p->m_isDart ? 0.18f : 0.4f));
        bool flipped = p->m_isUpsideDown;

        if (p->m_isDart) return (y < target) != flipped;
        float future = y + vy * FLY_PREDICT;
        if (p->m_isShip) return (future < target) != flipped;

        // UFO and swing use short taps
        if (m_fields->holding) return false;
        if (m_fields->cooldown > 0) {
            m_fields->cooldown--;
            return false;
        }
        bool tap = p->m_isSwing ? (future < target) != flipped
                 : flipped      ? future > target + 8.f
                                : future < target - 8.f;
        if (tap) m_fields->cooldown = 24;
        return tap;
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

    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        g_enabled = Mod::get()->getSavedValue<bool>("enabled", true);
        g_learner.load(Mod::get()->getSavedValue<std::string>(saveKey(level), ""));
        g_died = g_skipTry = false;
        return PlayLayer::init(level, useReplay, dontCreateObjects);
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        // GD also calls this once without killing anyone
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
            Mod::get()->setSavedValue<std::string>(saveKey(m_level), g_learner.save());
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

// buttons in the pause menu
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
    }

    void onToggleAuto(CCObject* sender) {
        g_enabled = !g_enabled;
        g_skipTry = true;
        Mod::get()->setSavedValue<bool>("enabled", g_enabled);
        auto button = static_cast<CCMenuItemSpriteExtra*>(sender);
        auto sprite = static_cast<ButtonSprite*>(button->getNormalImage());
        sprite->setString(g_enabled ? "Auto: ON" : "Auto: OFF");
    }

    // forget everything learned on this level (restart the level after)
    void onClearPath(CCObject*) {
        if (auto pl = PlayLayer::get()) {
            g_learner.load("");
            g_skipTry = true;
            Mod::get()->setSavedValue<std::string>(saveKey(pl->m_level), "");
        }
    }
};
