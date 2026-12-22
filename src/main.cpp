#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <cmath>

using namespace geode::prelude;

class $modify(AutoPlayLayer, PlayLayer) {
    struct Fields {
        bool wasHolding = false;
    };

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);

        if (!m_player1 || m_player1->m_isDead || !m_objects) return;

        if (m_fields->wasHolding) {
            m_player1->releaseButton(PlayerButton::Jump);
            m_fields->wasHolding = false;
        }

        if (!m_player1->m_isOnGround) return;

        auto playerPos = m_player1->getPosition();

        float minAheadX  = 5.0f;
        float lookAheadX = 68.0f;
        float toleranceY = 26.0f;

        bool shouldJump = false;

        for (auto obj : CCArrayExt<GameObject*>(m_objects)) {
            if (!obj) continue;
            if (obj->m_objectType != GameObjectType::Hazard) continue;

            auto objPos = obj->getPosition();
            float dx = objPos.x - playerPos.x;
            float dy = std::abs(objPos.y - playerPos.y);

            if (dx > minAheadX && dx < lookAheadX && dy < toleranceY) {
                shouldJump = true;
                break;
            }
        }

        if (shouldJump) {
            m_player1->pushButton(PlayerButton::Jump);
            m_fields->wasHolding = true;
        }
    }
};
