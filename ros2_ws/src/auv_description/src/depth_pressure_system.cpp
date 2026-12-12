#include <algorithm>
#include <chrono>
#include <memory>
#include <random>
#include <string>

#include <gz/msgs/Utility.hh>
#include <gz/msgs/fluid_pressure.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/transport/Node.hh>
#include <gz/transport/TopicUtils.hh>

namespace auv
{
namespace systems
{
class DepthPressureSystem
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
      gzerr << "[DepthPressureSystem] Link [" << linkName
            << "] not found in model [" << model.Name(_ecm) << "].\n";
      return;
    }

    this->frameId = _sdf->Get<std::string>("frame_id", linkName).first;
    this->fluidDensity = _sdf->Get<double>("fluid_density", 1025.0).first;
    this->atmosphericPressure =
        _sdf->Get<double>("atmospheric_pressure", 101325.0).first;
    this->gravity = _sdf->Get<double>("gravity", 9.81).first;
    this->zOffset = _sdf->Get<double>("z_offset", 0.0).first;
    this->noiseStdDev = _sdf->Get<double>("noise_stddev", 0.0).first;
    const int seed = _sdf->Get<int>("noise_seed", 0).first;
    this->generator.seed(static_cast<std::mt19937::result_type>(seed));

    double rate = _sdf->Get<double>("update_rate", 20.0).first;
    if (rate <= 0.0)
    {
      gzerr << "[DepthPressureSystem] update_rate must be > 0, got [" << rate
            << "]. Using 20 Hz.\n";
      rate = 20.0;
    }
    this->period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / rate));

    std::string topic =
        _sdf->Get<std::string>("topic", "/bluerov2/depth/pressure").first;
    topic = gz::transport::TopicUtils::AsValidTopic(topic);
    if (topic.empty())
    {
      gzerr << "[DepthPressureSystem] Invalid topic.\n";
      return;
    }

    this->publisher = this->node.Advertise<gz::msgs::FluidPressure>(topic);
    if (!this->publisher)
    {
      gzerr << "[DepthPressureSystem] Failed to advertise [" << topic << "].\n";
      return;
    }

    this->configured = true;
    gzmsg << "[DepthPressureSystem] Publishing [" << topic << "] at " << rate
          << " Hz, frame [" << this->frameId << "].\n";
  }

  public: void PostUpdate(const gz::sim::UpdateInfo &_info,
                          const gz::sim::EntityComponentManager &_ecm) override
  {
    if (!this->configured || _info.paused)
      return;

    if (_info.simTime < this->nextPublish)
      return;

    const gz::math::Pose3d pose =
        gz::sim::worldPose(this->linkEntity, _ecm);
    const double depth = std::max(0.0, -(pose.Pos().Z() + this->zOffset));
    double pressure = this->atmosphericPressure +
        this->fluidDensity * this->gravity * depth;

    if (this->noiseStdDev > 0.0)
    {
      std::normal_distribution<double> noise(0.0, this->noiseStdDev);
      pressure += noise(this->generator);
    }

    gz::msgs::FluidPressure msg;
    auto *header = msg.mutable_header();
    *header->mutable_stamp() = gz::msgs::Convert(_info.simTime);
    auto *frame = header->add_data();
    frame->set_key("frame_id");
    frame->add_value(this->frameId);

    msg.set_pressure(pressure);
    msg.set_variance(this->noiseStdDev * this->noiseStdDev);

    this->publisher.Publish(msg);

    this->nextPublish += this->period;
    if (this->nextPublish <= _info.simTime)
      this->nextPublish = _info.simTime + this->period;
  }

  private: gz::sim::Entity linkEntity{gz::sim::kNullEntity};
  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher publisher;
  private: std::string frameId{"depth_link"};
  private: double fluidDensity{1025.0};
  private: double atmosphericPressure{101325.0};
  private: double gravity{9.81};
  private: double zOffset{0.0};
  private: double noiseStdDev{0.0};
  private: std::mt19937 generator;
  private: std::chrono::steady_clock::duration period{
      std::chrono::milliseconds(50)};
  private: std::chrono::steady_clock::duration nextPublish{0};
  private: bool configured{false};
};
}  // namespace systems
}  // namespace auv

GZ_ADD_PLUGIN(auv::systems::DepthPressureSystem,
              gz::sim::System,
              auv::systems::DepthPressureSystem::ISystemConfigure,
              auv::systems::DepthPressureSystem::ISystemPostUpdate)

GZ_ADD_PLUGIN_ALIAS(auv::systems::DepthPressureSystem,
                    "auv::systems::DepthPressureSystem")
