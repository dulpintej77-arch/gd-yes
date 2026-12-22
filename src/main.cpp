#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>
#include <vector>

using namespace geode::prelude;

namespace {
    bool g_autoPlayEnabled = true;

    // Cube physics converted from community 1x-block-time values
    // (1x speed = 311.58 units/s, 1 block = 30 units, T = 30 / 311.58 s)
    constexpr float kBlockSize          = 30.0f;
    constexpr float kDefaultSpeed       = 311.58f;   // units/s at 1x speed
    constexpr float kCubeGravity        = 2834.8f;   // units/s^2 (0.876 * 30 / T^2)
    constexpr float kCubeJumpVel        = 608.3f;    // units/s   (1.9522 * 30 / T)
    constexpr float kCubeTerminalVel    = 810.1f;    // units/s   (2.6 * 30 / T)
    constexpr float kPhysicsDt          = 1.0f / 240.0f;
    constexpr int   kRolloutTicks       = 136;       // ~0.567 s (> 1 full jump arc)
    constexpr float kBlockSideKillDepth = 10.5f;     // lethal side penetration depth

    struct CachedObstacle {
        float minX;
        float maxX;
        float minY;
        float maxY;
        bool isHazard;
    };

    struct SimResult {
        int survivedTicks = 0;
        bool reachedHorizon = false;
        bool landedSafely = false;
    };

    inline bool rectsOverlap(
        float aMinX, float aMaxX, float aMinY, float aMaxY,
        float bMinX, float bMaxX, float bMinY, float bMaxY
    ) {
        return (aMaxX > bMinX && aMinX < bMaxX && aMaxY > bMinY && aMinY < bMaxY);
    }

    class AutoPlayToggleNode : public cocos2d::CCLayer {
    private:
        cocos2d::CCPoint m_touchStart{};
        bool m_dragging = false;
        cocos2d::CCLabelBMFont* m_label = nullptr;
        cocos2d::CCLayerColor* m_bg = nullptr;

    public:
        static AutoPlayToggleNode* create() {
            auto ret = new AutoPlayToggleNode();
            if (ret && ret->init()) {
                ret->autorelease();
                return ret;
            }
            CC_SAFE_DELETE(ret);
            return nullptr;
        }

        bool init() override {
            if (!CCLayer::init()) return false;

            const cocos2d::CCSize size{104.f, 38.f};
            setContentSize(size);
            setAnchorPoint({0.5f, 0.5f});
            ignoreAnchorPointForPosition(false);
            setTouchEnabled(true);

            m_bg = cocos2d::CCLayerColor::create({20, 20, 28, 220}, size.width, size.height);
            addChild(m_bg);

            m_label = cocos2d::CCLabelBMFont::create("AUTO: ON", "bigFont.fnt");
            m_label->setScale(0.40f);
            m_label->setPosition({size.width * 0.5f, size.height * 0.5f});
            addChild(m_label);

            auto mod = Mod::get();
            auto winSize = cocos2d::CCDirector::sharedDirector()->getWinSize();
            float x = mod->getSavedValue<float>("btn-x", winSize.width * 0.84f);
            float y = mod->getSavedValue<float>("btn-y", winSize.height * 0.82f);
            setPosition({
                std::clamp(x, size.width * 0.5f, winSize.width - size.width * 0.5f),
                std::clamp(y, size.height * 0.5f, winSize.height - size.height * 0.5f)
            });

            refreshVisuals();
            return true;
        }

        void registerWithTouchDispatcher() override {
            cocos2d::CCTouchDispatcher::sharedDirector()->addTargetedDelegate(
                this, INT_MIN + 1, true
            );
        }

        void refreshVisuals() {
            if (!m_label || !m_bg) return;
            if (g_autoPlayEnabled) {
                m_label->setString("AUTO: ON");
                m_bg->setColor({28, 145, 72});
            } else {
                m_label->setString("AUTO: OFF");
                m_bg->setColor({155, 42, 42});
            }
        }

        bool ccTouchBegan(cocos2d::CCTouch* touch, cocos2d::CCEvent* /*event*/) override {
            if (!touch) return false;
            auto local = convertToNodeSpace(touch->getLocation());
            auto size = getContentSize();
            if (local.x < 0.f || local.y < 0.f || local.x > size.width || local.y > size.height) {
                return false;
            }
            m_touchStart = touch->getLocation();
            m_dragging = false;
            return true;
        }

        void ccTouchMoved(cocos2d::CCTouch* touch, cocos2d::CCEvent* /*event*/) override {
            if (!touch) return;
            auto pos = touch->getLocation();
            if (ccpDistance(pos, m_touchStart) > 10.f) {
                m_dragging = true;
            }
            if (m_dragging) {
                auto winSize = cocos2d::CCDirector::sharedDirector()->getWinSize();
                auto size = getContentSize();
                setPosition({
                    std::clamp(pos.x, size.width * 0.5f, winSize.width - size.width * 0.5f),
                    std::clamp(pos.y, size.height * 0.5f, winSize.height - size.height * 0.5f)
                });
            }
        }

        void ccTouchEnded(cocos2d::CCTouch* /*touch*/, cocos2d::CCEvent* /*event*/) override {
            if (!m_dragging) {
                g_autoPlayEnabled = !g_autoPlayEnabled;
                refreshVisuals();
            } else {
                auto mod = Mod::get();
                auto pos = getPosition();
                mod->setSavedValue<float>("btn-x", pos.x);
                mod->setSavedValue<float>("btn-y", pos.y);
            }
            m_dragging = false;
        }
    };
}

class $modify(SmartAutoPlayLayer, PlayLayer) {
    struct Fields {
        std::vector<CachedObstacle> m_obstacles;
        bool m_cacheBuilt = false;
        size_t m_cachedObjectCount = 0;

        bool m_holdingJump = false;
        bool m_hasPrevPos = false;
        float m_prevX = 0.f;
        float m_prevY = 0.f;
        float m_measuredSpeed = kDefaultSpeed;
        float m_measuredVy = 0.f;
        float m_baseGroundY = 105.f;
        bool m_baseGroundCaptured = false;

        AutoPlayToggleNode* m_toggleBtn = nullptr;
    };

    bool init(GJGameLevel* level, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;

        auto toggle = AutoPlayToggleNode::create();
        toggle->setZOrder(999);
        this->addChild(toggle);
        m_fields->m_toggleBtn = toggle;

        rebuildCache();
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        releaseIfHolding();
        m_fields->m_hasPrevPos = false;
        m_fields->m_measuredSpeed = kDefaultSpeed;
        m_fields->m_measuredVy = 0.f;
        m_fields->m_baseGroundCaptured = false;
        m_fields->m_cacheBuilt = false;
    }

    void rebuildCache() {
        m_fields->m_obstacles.clear();
        if (!m_objects) return;

        size_t count = m_objects->count();
        m_fields->m_obstacles.reserve(count);

        for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
            if (!obj) continue;
            bool isHazard = (obj->m_objectType == GameObjectType::Hazard);
            bool isSolid  = (obj->m_objectType == GameObjectType::Solid);
            if (!isHazard && !isSolid) continue;

            auto rect = obj->getObjectRect();
            if (rect.size.width <= 0.f || rect.size.height <= 0.f) continue;

            float minX = rect.getMinX();
            float maxX = rect.getMaxX();
            float minY = rect.getMinY();
            float maxY = rect.getMaxY();

            // Modest inward trim on hazards to approximate GD's smaller inner spike hitbox
            if (isHazard) {
                float padX = std::min(3.5f, rect.size.width * 0.18f);
                float padY = std::min(3.5f, rect.size.height * 0.18f);
                minX += padX;
                maxX -= padX;
                minY += padY;
                maxY -= padY;
            }

            m_fields->m_obstacles.push_back({minX, maxX, minY, maxY, isHazard});
        }

        std::sort(
            m_fields->m_obstacles.begin(),
            m_fields->m_obstacles.end(),
            [](const CachedObstacle& a, const CachedObstacle& b) {
                return a.minX < b.minX;
            }
        );

        m_fields->m_cachedObjectCount = count;
        m_fields->m_cacheBuilt = true;
    }

    size_t lowerBoundX(float x) const {
        const auto& obs = m_fields->m_obstacles;
        auto it = std::lower_bound(
            obs.begin(),
            obs.end(),
            x - 60.f,
            [](const CachedObstacle& o, float val) { return o.minX < val; }
        );
        return static_cast<size_t>(it - obs.begin());
    }

    SimResult simulateCube(
        float startX,
        float startY,
        float halfW,
        float halfH,
        float speedX,
        bool upsideDown,
        bool jumpImmediately
    ) const {
        SimResult res;
        float x = startX;
        float y = startY;
        float vy = jumpImmediately
            ? (upsideDown ? -kCubeJumpVel : kCubeJumpVel)
            : 0.f;
        float gravSign = upsideDown ? 1.f : -1.f;
        float groundY = m_fields->m_baseGroundY;

        size_t startIdx = lowerBoundX(startX);
        const auto& obs = m_fields->m_obstacles;

        for (int t = 1; t <= kRolloutTicks; ++t) {
            float prevY = y;
            x += speedX * kPhysicsDt;
            vy += gravSign * kCubeGravity * kPhysicsDt;
            vy = std::clamp(vy, -kCubeTerminalVel, kCubeTerminalVel);
            y += vy * kPhysicsDt;

            if (!upsideDown && y - halfH < groundY) {
                y = groundY + halfH;
                vy = 0.f;
                res.landedSafely = true;
            }

            float pMinX = x - halfW;
            float pMaxX = x + halfW;
            float pMinY = y - halfH;
            float pMaxY = y + halfH;

            bool crashed = false;

            for (size_t i = startIdx; i < obs.size(); ++i) {
                const auto& o = obs[i];
                if (o.minX > pMaxX + 2.f) break;
                if (o.maxX < pMinX) continue;

                if (!rectsOverlap(pMinX, pMaxX, pMinY, pMaxY, o.minX, o.maxX, o.minY, o.maxY)) {
                    continue;
                }

                if (o.isHazard) {
                    crashed = true;
                    break;
                }

                // Safe top landing (or ceiling landing when inverted) vs. lethal side wall hit
                if (!upsideDown) {
                    float prevBottom = prevY - halfH;
                    float penetrationTop = o.maxY - pMinY;
                    if ((prevBottom >= o.maxY - 6.f || penetrationTop <= kBlockSideKillDepth) && vy <= 0.f) {
                        y = o.maxY + halfH;
                        pMinY = y - halfH;
                        pMaxY = y + halfH;
                        vy = 0.f;
                        res.landedSafely = true;
                    } else {
                        crashed = true;
                        break;
                    }
                } else {
                    float prevTop = prevY + halfH;
                    float penetrationBot = pMaxY - o.minY;
                    if ((prevTop <= o.minY + 6.f || penetrationBot <= kBlockSideKillDepth) && vy >= 0.f) {
                        y = o.minY - halfH;
                        pMinY = y - halfH;
                        pMaxY = y + halfH;
                        vy = 0.f;
                        res.landedSafely = true;
                    } else {
                        crashed = true;
                        break;
                    }
                }
            }

            if (crashed) {
                res.survivedTicks = t - 1;
                res.reachedHorizon = false;
                return res;
            }
            res.survivedTicks = t;
        }

        res.reachedHorizon = true;
        return res;
    }

    float computeShipTargetY(float px, float py, float speedX) const {
        const float lookOffsets[3] = {
            std::max(45.f, speedX * 0.16f),
            std::max(105.f, speedX * 0.34f),
            std::max(175.f, speedX * 0.56f)
        };

        float globalFloor = m_fields->m_baseGroundY + 18.f;
        float globalCeil  = m_fields->m_baseGroundY + 275.f;

        float weightedTarget = 0.f;
        float weightSum = 0.f;
        const float weights[3] = {0.50f, 0.32f, 0.18f};

        const auto& obs = m_fields->m_obstacles;

        for (int s = 0; s < 3; ++s) {
            float sxMin = px + lookOffsets[s] - 20.f;
            float sxMax = px + lookOffsets[s] + 20.f;

            std::vector<std::pair<float, float>> blocked;
            size_t idx = lowerBoundX(sxMin);
            for (size_t i = idx; i < obs.size(); ++i) {
                const auto& o = obs[i];
                if (o.minX > sxMax) break;
                if (o.maxX < sxMin) continue;
                float pad = o.isHazard ? 14.f : 10.f;
                blocked.push_back({o.minY - pad, o.maxY + pad});
            }

            if (blocked.empty()) {
                float fallbackY = std::clamp(py, globalFloor + 40.f, globalCeil - 40.f);
                weightedTarget += fallbackY * weights[s];
                weightSum += weights[s];
                continue;
            }

            std::sort(blocked.begin(), blocked.end());

            std::vector<std::pair<float, float>> merged;
            for (const auto& iv : blocked) {
                if (merged.empty() || iv.first > merged.back().second) {
                    merged.push_back(iv);
                } else {
                    merged.back().second = std::max(merged.back().second, iv.second);
                }
            }

            float bestMid = std::clamp(py, globalFloor + 30.f, globalCeil - 30.f);
            float bestGap = -1.f;
            float cur = globalFloor;

            for (const auto& iv : merged) {
                if (iv.first > cur) {
                    float gap = iv.first - cur;
                    if (gap > bestGap) {
                        bestGap = gap;
                        bestMid = 0.5f * (cur + iv.first);
                    }
                }
                cur = std::max(cur, iv.second);
            }
            if (globalCeil > cur) {
                float gap = globalCeil - cur;
                if (gap > bestGap) {
                    bestGap = gap;
                    bestMid = 0.5f * (cur + globalCeil);
                }
            }

            weightedTarget += bestMid * weights[s];
            weightSum += weights[s];
        }

        return (weightSum > 0.f) ? (weightedTarget / weightSum) : py;
    }

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);

        if (!g_autoPlayEnabled || !m_player1 || m_player1->m_isDead || !m_objects) {
            releaseIfHolding();
            return;
        }

        if (!m_fields->m_cacheBuilt || m_objects->count() != m_fields->m_cachedObjectCount) {
            rebuildCache();
        }

        auto pos = m_player1->getPosition();

        if (!m_fields->m_baseGroundCaptured && m_player1->m_isOnGround) {
            auto pRect = m_player1->getObjectRect();
            m_fields->m_baseGroundY = pRect.size.height > 0.f ? pRect.getMinY() : (pos.y - kBlockSize * 0.5f);
            m_fields->m_baseGroundCaptured = true;
        }

        if (m_fields->m_hasPrevPos && dt > 0.0005f && dt < 0.1f) {
            float rawSpeed = (pos.x - m_fields->m_prevX) / dt;
            if (rawSpeed > 150.f && rawSpeed < 700.f) {
                m_fields->m_measuredSpeed = 0.75f * m_fields->m_measuredSpeed + 0.25f * rawSpeed;
            }
            float rawVy = (pos.y - m_fields->m_prevY) / dt;
            m_fields->m_measuredVy = 0.65f * m_fields->m_measuredVy + 0.35f * rawVy;
        }
        m_fields->m_prevX = pos.x;
        m_fields->m_prevY = pos.y;
        m_fields->m_hasPrevPos = true;

        if (m_player1->m_isShip) {
            float targetY = computeShipTargetY(pos.x, pos.y, m_fields->m_measuredSpeed);
            float errorY = targetY - pos.y;
            float desiredVy = std::clamp(errorY * 5.2f, -320.f, 320.f);
            setJumpHeld(m_fields->m_measuredVy < desiredVy - 18.f);
            return;
        }

        if (!m_player1->m_isOnGround) {
            releaseIfHolding();
            return;
        }

        auto pRect = m_player1->getObjectRect();
        float halfW = (pRect.size.width > 4.f)  ? pRect.size.width * 0.5f  : kBlockSize * 0.5f;
        float halfH = (pRect.size.height > 4.f) ? pRect.size.height * 0.5f : kBlockSize * 0.5f;

        SimResult stayResult = simulateCube(
            pos.x, pos.y, halfW, halfH,
            m_fields->m_measuredSpeed, m_player1->m_isUpsideDown, false
        );

        if (stayResult.reachedHorizon) {
            releaseIfHolding();
            return;
        }

        SimResult jumpResult = simulateCube(
            pos.x, pos.y, halfW, halfH,
            m_fields->m_measuredSpeed, m_player1->m_isUpsideDown, true
        );

        bool urgentThreat = stayResult.survivedTicks <= 42;
        bool jumpBetter   = jumpResult.reachedHorizon || (jumpResult.survivedTicks > stayResult.survivedTicks + 6);

        if (jumpBetter && urgentThreat) {
            setJumpHeld(true);
        } else {
            releaseIfHolding();
        }
    }

    void setJumpHeld(bool hold) {
        if (hold && !m_fields->m_holdingJump) {
            m_fields->m_holdingJump = true;
            this->handleButton(true, 1, true);
        } else if (!hold && m_fields->m_holdingJump) {
            releaseIfHolding();
        }
    }

    void releaseIfHolding() {
        if (m_fields->m_holdingJump) {
            m_fields->m_holdingJump = false;
            this->handleButton(false, 1, true);
        }
    }
};
