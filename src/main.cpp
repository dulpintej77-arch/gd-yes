#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <algorithm>
#include <cmath>

using namespace geode::prelude;

namespace {
    bool g_autoPlayEnabled = true;

    struct SectionStats {
        int spikeCount = 0;
        float nearestHazardDx = 999999.f;
        float nearestBlockTopY = -999999.f;
        float nearestBlockDx = 999999.f;
        bool hasGroundAhead = false;
    };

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

            const cocos2d::CCSize size{96.f, 38.f};
            setContentSize(size);
            setAnchorPoint({0.5f, 0.5f});
            setTouchEnabled(true);
            setTouchMode(cocos2d::kCCTouchesOneByOne);

            m_bg = cocos2d::CCLayerColor::create({20, 20, 28, 210}, size.width, size.height);
            addChild(m_bg);

            m_label = cocos2d::CCLabelBMFont::create("AUTO: ON", "bigFont.fnt");
            m_label->setScale(0.42f);
            m_label->setPosition({size.width * 0.5f, size.height * 0.5f});
            addChild(m_label);

            auto mod = Mod::get();
            auto winSize = cocos2d::CCDirector::sharedDirector()->getWinSize();
            float x = mod->getSavedValue<float>("btn-x", winSize.width * 0.85f);
            float y = mod->getSavedValue<float>("btn-y", winSize.height * 0.82f);
            setPosition({x, y});

            refreshVisuals();
            return true;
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

        bool ccTouchBegan(cocos2d::CCTouch* touch, cocos2d::CCEvent* event) override {
            auto local = convertToNodeSpace(touch->getLocation());
            auto size = getContentSize();
            if (local.x < 0 || local.y < 0 || local.x > size.width || local.y > size.height) {
                return false;
            }
            m_touchStart = touch->getLocation();
            m_dragging = false;
            return true;
        }

        void ccTouchMoved(cocos2d::CCTouch* touch, cocos2d::CCEvent* event) override {
            auto pos = touch->getLocation();
            if (ccpDistance(pos, m_touchStart) > 10.f) {
                m_dragging = true;
            }
            if (m_dragging) {
                auto winSize = cocos2d::CCDirector::sharedDirector()->getWinSize();
                auto size = getContentSize();
                float clampedX = std::clamp(pos.x, size.width * 0.5f, winSize.width - size.width * 0.5f);
                float clampedY = std::clamp(pos.y, size.height * 0.5f, winSize.height - size.height * 0.5f);
                setPosition({clampedX, clampedY});
            }
        }

        void ccTouchEnded(cocos2d::CCTouch* touch, cocos2d::CCEvent* event) override {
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
        bool m_holdingJump = false;
        int m_holdFrames = 0;
        float m_shipAnchorY = 0.f;
        bool m_hasShipAnchor = false;
        AutoPlayToggleNode* m_toggleBtn = nullptr;
    };

    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;

        auto toggle = AutoPlayToggleNode::create();
        toggle->setZOrder(999);
        this->addChild(toggle);
        m_fields->m_toggleBtn = toggle;
        return true;
    }

    void update(float dt) {
        PlayLayer::update(dt);

        if (!g_autoPlayEnabled || !m_player1) {
            m_fields->m_hasShipAnchor = false;
            releaseIfHolding();
            return;
        }

        auto playerPos = m_player1->getPosition();
        bool isShip = m_player1->m_isShip;

        if (isShip) {
            if (!m_fields->m_hasShipAnchor) {
                m_fields->m_shipAnchorY = std::clamp(playerPos.y, 60.f, 260.f);
                m_fields->m_hasShipAnchor = true;
            }
            SectionStats stats = scanAhead(playerPos, true);
            float targetY = m_fields->m_shipAnchorY;
            if (stats.nearestHazardDx < 90.f) {
                targetY += 34.f;
            }
            float diff = targetY - playerPos.y;
            setJumpHeld(diff > 8.f);
            return;
        }

        m_fields->m_hasShipAnchor = false;
        SectionStats stats = scanAhead(playerPos, false);

        float baseLookahead = 72.f;
        if (stats.spikeCount >= 3) {
            baseLookahead = 104.f;
        } else if (stats.spikeCount == 2) {
            baseLookahead = 88.f;
        }

        bool spikeThreat = stats.nearestHazardDx <= baseLookahead;
        bool blockStepThreat = (stats.nearestBlockDx <= 56.f) &&
                               (stats.nearestBlockTopY > playerPos.y - 8.f) &&
                               (stats.nearestBlockTopY < playerPos.y + 52.f);

        bool shouldStartJump = (spikeThreat || blockStepThreat) && m_player1->m_isOnGround;

        if (shouldStartJump) {
            m_fields->m_holdFrames = (stats.spikeCount >= 3) ? 14 : 8;
            setJumpHeld(true);
        } else if (m_fields->m_holdFrames > 0) {
            m_fields->m_holdFrames--;
            setJumpHeld(true);
        } else {
            releaseIfHolding();
        }
    }

    SectionStats scanAhead(cocos2d::CCPoint p, bool /*isShip*/) {
        SectionStats out;
        for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
            if (!obj) continue;
            auto pos = obj->getPosition();
            float dx = pos.x - p.x;
            if (dx < -10.f || dx > 160.f) continue;

            float dy = std::abs(pos.y - p.y);
            if (obj->m_objectType == GameObjectType::Hazard) {
                if (dy < 46.f && dx >= 0.f) {
                    out.spikeCount++;
                    if (dx < out.nearestHazardDx) out.nearestHazardDx = dx;
                }
            } else if (obj->m_objectType == GameObjectType::Solid) {
                float topY = pos.y + 15.f;
                if (dx >= 0.f && dx < out.nearestBlockDx) {
                    out.nearestBlockDx = dx;
                    out.nearestBlockTopY = topY;
                }
                if (topY > p.y - 12.f) out.hasGroundAhead = true;
            }
        }
        return out;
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
