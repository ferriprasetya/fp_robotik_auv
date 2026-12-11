#include <chrono>
#include <memory>
#include <random>
#include <string>

#include <gz/msgs/twist_with_covariance.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/LinearVelocity.hh>
#include <gz/transport/Node.hh>
#include <gz/transport/TopicUtils.hh>

namespace auv
{
namespace systems
{
class DvlSensorSystem
    : public gz::sim::System,
      public gz::sim::ISystemConfigure,
      public gz::sim::ISystemPostUpdate
{
  public: void Configure(const gz::sim::Entity &_entity,
                         const std::shared_ptr<const sdf::Element> &_sdf,
                         gz::sim::EntityComponentManager &_ecm,
                         gz::sim::EventManager &) override
  {
    gz::sim::Model model(_entity);
    const std::string linkName =
        _sdf->Get<std::string>("link_name", "base_link").first;
    this->linkEntity = model.LinkByName(_ecm, linkName);
    if (this->linkEntity == gz::sim::kNullEntity)
    {
      gzerr << "[DvlSensorSystem] Link [" << linkName
            << "] not found in model [" << model.Name(_ecm) << "].\n";
      return;
    }

    this->noiseStdDev = _sdf->Get<double>("noise_stddev", 0.0).first;
    const int seed = _sdf->Get<int>("noise_seed", 0).first;
    this->generator.seed(static_cast<std::mt19937::result_type>(seed));

    double rate = _sdf->Get<double>("update_rate", 10.0).first;
    if (rate <= 0.0)
    {
      gzerr << "[DvlSensorSystem] update_rate must be > 0, got [" << rate
            << "]. Using 10 Hz.\n";
      rate = 10.0;
    }
    this->period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / rate));

    std::string topic =
        _sdf->Get<std::string>("topic", "/bluerov2/dvl/velocity").first;
    topic = gz::transport::TopicUtils::AsValidTopic(topic);
    if (topic.empty())
    {
      gzerr << "[DvlSensorSystem] Invalid topic.\n";
      return;
    }

    this->publisher = this->node.Advertise<gz::msgs::TwistWithCovariance>(topic);
    if (!this->publisher)
    {
      gzerr << "[DvlSensorSystem] Failed to advertise [" << topic << "].\n";
      return;
    }

    this->configured = true;
    gzmsg << "[DvlSensorSystem] Publishing [" << topic << "] at " << rate
          << " Hz for link [" << linkName << "].\n";
  }

  public: void PostUpdate(const gz::sim::UpdateInfo &_info,
                          const gz::sim::EntityComponentManager &_ecm) override
  {
    if (!this->configured || _info.paused)
      return;

    if (_info.simTime < this->nextPublish)
      return;

    auto *linearVelocity =
        _ecm.Component<gz::sim::components::WorldLinearVelocity>(
            this->linkEntity);
    if (!linearVelocity)
      return;

    const gz::math::Pose3d pose =
        gz::sim::worldPose(this->linkEntity, _ecm);
    gz::math::Vector3d velocity =
        pose.Rot().RotateVectorReverse(linearVelocity->Data());

    if (this->noiseStdDev > 0.0)
    {
      std::normal_distribution<double> noise(0.0, this->noiseStdDev);
      velocity.X(velocity.X() + noise(this->generator));
      velocity.Y(velocity.Y() + noise(this->generator));
      velocity.Z(velocity.Z() + noise(this->generator));
    }

    gz::msgs::TwistWithCovariance msg;
    auto *linear = msg.mutable_twist()->mutable_linear();
    linear->set_x(velocity.X());
    linear->set_y(velocity.Y());
    linear->set_z(velocity.Z());

    // gz.msgs.TwistWithCovariance has no header; the covariance is a Float_V
    // in row-major 6x6 order.  ros_gz_bridge converts this to a
    // TwistWithCovarianceStamped with the bridge's own stamp.
    auto *covariance = msg.mutable_covariance()->mutable_data();
    covariance->Resize(36, 0.0f);
    const float variance = static_cast<float>(
        this->noiseStdDev * this->noiseStdDev);
    covariance->Set(0, variance);
    covariance->Set(7, variance);
    covariance->Set(14, variance);
    covariance->Set(21, 1e6f);
    covariance->Set(28, 1e6f);
    covariance->Set(35, 1e6f);

    this->publisher.Publish(msg);

    this->nextPublish += this->period;
    if (this->nextPublish <= _info.simTime)
      this->nextPublish = _info.simTime + this->period;
  }

  private: gz::sim::Entity linkEntity{gz::sim::kNullEntity};
  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher publisher;
  private: double noiseStdDev{0.0};
  private: std::mt19937 generator;
  private: std::chrono::steady_clock::duration period{
      std::chrono::milliseconds(100)};
  private: std::chrono::steady_clock::duration nextPublish{0};
  private: bool configured{false};
};
}  // namespace systems
}  // namespace auv

GZ_ADD_PLUGIN(auv::systems::DvlSensorSystem,
              gz::sim::System,
              auv::systems::DvlSensorSystem::ISystemConfigure,
              auv::systems::DvlSensorSystem::ISystemPostUpdate)

GZ_ADD_PLUGIN_ALIAS(auv::systems::DvlSensorSystem,
                    "auv::systems::DvlSensorSystem")
