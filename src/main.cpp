// Auto play for Geometry Dash (Geode). Targets GD 2.2081+ bindings.
#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

using namespace geode::prelude;

static bool g_enabled = true;

// ---------- Tuning (change these if jumps are early or late) ----------
static constexpr float TICK_RATE   = 240.f;  // physics steps per second
static constexpr float CUBE_AIR    = 0.43f;  // cube jump duration, seconds
static constexpr float SPIKE_BIAS  = 0.f;    // + jumps earlier, - jumps later
static constexpr float BLOCK_LEAD  = 0.38f;  // fraction of jump length
static constexpr float FLY_PREDICT = 0.12f;  // ship look-ahead, seconds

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
    struct Fields {
        std::vector<GameObject*> objects;  // sorted by x
        GameObject* lastOrb = nullptr;
        bool holding = false;
        int holdTicks = 0;
        int cooldown = 0;
        float lastX = 0.f;
        float lastY = 0.f;
        float flyFloor = 90.f;
        bool wasFlying = false;
    };

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) this->botTick();
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    void setHold(bool down) {
        if (m_fields->holding == down) return;
        m_fields->holding = down;
        this->handleButton(down, 1, true);
    }

    // press now, release after n ticks
    void press(int n) {
        this->setHold(true);
        m_fields->holdTicks = n;
    }

    void buildCache() {
        auto& list = m_fields->objects;
        for (auto* o : CCArrayExt<GameObject*>(m_objects)) {
            if (o && (isSolid(o) || isHazard(o) || isOrb(o))) list.push_back(o);
        }
        std::sort(list.begin(), list.end(), [](GameObject* a, GameObject* b) {
            return a->getPositionX() < b->getPositionX();
        });
    }

    // objects between x - 90 and x + range
    std::vector<GameObject*> nearby(float x, float range) {
        auto& list = m_fields->objects;
        auto it = std::lower_bound(list.begin(), list.end(), x - 90.f,
            [](GameObject* o, float v) { return o->getPositionX() < v; });
        std::vector<GameObject*> out;
        for (; it != list.end() && (*it)->getPositionX() <= x + range; ++it) {
            out.push_back(*it);
        }
        return out;
    }

    void botTick() {
        // skip the level editor
        if (static_cast<GJBaseGameLayer*>(PlayLayer::get()) != this) return;

        auto p = m_player1;
        if (!g_enabled || !p || p->m_isDead) {
            this->setHold(false);
            m_fields->holdTicks = 0;
            return;
        }

        float x = p->getPositionX();
        float y = p->getPositionY();

        if (x < m_fields->lastX - 60.f) {  // restart or checkpoint
            this->setHold(false);
            m_fields->holdTicks = 0;
            m_fields->lastOrb = nullptr;
            m_fields->wasFlying = false;
            m_fields->objects.clear();
            m_fields->lastY = y;
        }
        m_fields->lastX = x;

        if (m_fields->objects.empty()) this->buildCache();

        float vy = (y - m_fields->lastY) * TICK_RATE;
        m_fields->lastY = y;
        if (std::abs(vy) > 1500.f) vy = 0.f;  // teleport

        if (m_fields->cooldown > 0) m_fields->cooldown--;

        bool flying = p->m_isShip || p->m_isBird || p->m_isDart || p->m_isSwing;
        if (flying && !m_fields->wasFlying) {
            m_fields->flyFloor = std::max(90.f, y - 150.f);
        }
        m_fields->wasFlying = flying;

        // finish a timed press first
        if (!flying && m_fields->holdTicks > 0) {
            if (--m_fields->holdTicks == 0) this->setHold(false);
            return;
        }

        if (this->tryOrb(p)) return;

        if (flying) this->flyLogic(p, x, y, vy);
        else this->groundLogic(p, x, y);
    }

    bool tryOrb(PlayerObject* p) {
        float size = 30.f * p->m_vehicleSize;
        CCRect me(p->getPositionX() - size / 2, p->getPositionY() - size / 2, size, size);
        for (auto* o : this->nearby(p->getPositionX(), 60.f)) {
            if (!isOrb(o) || o == m_fields->lastOrb) continue;
            if (!me.intersectsRect(o->getObjectRect())) continue;
            m_fields->lastOrb = o;
            this->setHold(false);
            this->press(3);
            return true;
        }
        return false;
    }

    // cube, robot, ball, spider
    void groundLogic(PlayerObject* p, float x, float y) {
        if (!p->m_isOnGround) {
            this->setHold(false);
            return;
        }

        float half = 15.f * p->m_vehicleSize;
        float speed = speedOf(p);
        float jumpLen = speed * CUBE_AIR * (p->m_vehicleSize < 1.f ? 0.8f : 1.f);
        float dir = p->m_isUpsideDown ? -1.f : 1.f;

        // "height" is measured away from the surface the player runs on
        float bottom = y * dir - half;
        float top = y * dir + half;
        float front = x + half;

        bool blockAhead = false;
        std::vector<std::pair<float, float>> spikes;

        for (auto* o : this->nearby(x, jumpLen + 120.f)) {
            if (isOrb(o)) continue;
            CCRect r = o->getObjectRect();
            float lo = dir > 0 ? r.getMinY() : -r.getMaxY();
            float hi = dir > 0 ? r.getMaxY() : -r.getMinY();

            if (isHazard(o)) {
                if (r.getMaxX() > x - half && hi > bottom + 1.f && lo < top + 15.f) {
                    spikes.push_back({r.getMinX(), r.getMaxX()});
                }
            } else if (hi > bottom + 4.f && lo < top) {
                float gap = r.getMinX() - front;
                if (gap > -2.f && gap <= speed * CUBE_AIR * BLOCK_LEAD) blockAhead = true;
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
                // center the jump over the whole group (double, triple spike)
                spikeNow = (start + end) / 2.f - x <= jumpLen / 2.f + SPIKE_BIAS;
            }
        }

        if (!spikeNow && !blockAhead) {
            this->setHold(false);
            return;
        }

        if (p->m_isRobot) this->press(blockAhead ? 50 : 36);
        else this->press(3);
    }

    // find the middle of the open space ahead, closest to the player
    float findGap(float x, float y, float half, float range) {
        float floor = m_fields->flyFloor;
        float ceil = floor + 300.f;
        std::vector<std::pair<float, float>> walls;

        for (auto* o : this->nearby(x, range)) {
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
    void flyLogic(PlayerObject* p, float x, float y, float vy) {
        float half = (p->m_isDart ? 5.f : 15.f) * p->m_vehicleSize;
        float speed = speedOf(p);
        float target = this->findGap(x, y, half, speed * (p->m_isDart ? 0.18f : 0.4f));
        bool flipped = p->m_isUpsideDown;

        if (p->m_isDart) {  // wave: hold = go up
            this->setHold((y < target) != flipped);
        } else if (p->m_isShip) {
            float future = y + vy * FLY_PREDICT;
            this->setHold((future < target) != flipped);
        } else {
            // UFO and swing use taps
            if (m_fields->holding) {
                if (m_fields->holdTicks > 0) m_fields->holdTicks--;
                if (m_fields->holdTicks == 0) this->setHold(false);
                return;
            }
            if (m_fields->cooldown > 0) return;

            float future = y + vy * FLY_PREDICT;
            bool tap;
            if (p->m_isSwing) {
                bool wantUp = future < target;
                bool goingUp = flipped;
                tap = wantUp != goingUp;
            } else {
                tap = flipped ? (future > target + 8.f) : (future < target - 8.f);
            }
            if (tap) {
                this->press(3);
                m_fields->cooldown = 24;
            }
        }
    }
};

// ON/OFF button in the pause menu
class $modify(AutoPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();
        g_enabled = Mod::get()->getSavedValue<bool>("enabled", true);

        auto sprite = ButtonSprite::create(g_enabled ? "Auto: ON" : "Auto: OFF");
        sprite->setScale(0.6f);
        auto button = CCMenuItemSpriteExtra::create(
            sprite, this, menu_selector(AutoPauseLayer::onToggleAuto));

        auto menu = CCMenu::create();
        menu->addChild(button);
        auto win = CCDirector::sharedDirector()->getWinSize();
        menu->setPosition({win.width - 60.f, 25.f});
        this->addChild(menu, 100);
    }

    void onToggleAuto(CCObject* sender) {
        g_enabled = !g_enabled;
        Mod::get()->setSavedValue<bool>("enabled", g_enabled);
        auto button = static_cast<CCMenuItemSpriteExtra*>(sender);
        auto sprite = static_cast<ButtonSprite*>(button->getNormalImage());
        sprite->setString(g_enabled ? "Auto: ON" : "Auto: OFF");
    }
};
