// GustForce: random horizontal (and weak vertical) force on one link, for the ArduPilot scenario
// sim (sim/ap/). First-order Gauss-Markov per axis in the world frame, advanced in sim time, so a
// run is repeatable for a given seed and does not depend on the real-time factor.
//
//   <plugin filename="GustForce" name="gz::sim::systems::GustForce">
//     <link_name>iris_with_standoffs::base_link</link_name>
//     <std_xy>0.6</std_xy>   N, 1-sigma per horizontal axis
//     <std_z>0.2</std_z>     N
//     <tau>1.5</tau>         s, correlation time
//     <seed>1</seed>
//     optional wind (sim/ap/p2p_test.py, docs/competition-p2p.md):
//     <wind>3 0</wind>        m/s, mean wind in the world frame (x y)
//     <drag>0.03</drag>       N/(m/s)^2: F = drag |v_air| v_air, v_air = wind - link velocity
//     <zone>xmin xmax ymin ymax zmin zmax wx wy</zone>   extra wind inside a box (fans), repeatable
//   </plugin>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/math/Vector3.hh>

#include <chrono>
#include <sstream>
#include <vector>
#include <gz/math/Vector2.hh>
#include <random>

namespace gz::sim::systems {
class GustForce : public System, public ISystemConfigure, public ISystemPreUpdate {
 public:
  void Configure(const Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                 EntityComponentManager &_ecm, EventManager &) override {
    Model model(_entity);
    this->linkName = _sdf->Get<std::string>("link_name", "base_link").first;
    this->stdXY = _sdf->Get<double>("std_xy", 0.6).first;
    this->stdZ = _sdf->Get<double>("std_z", 0.2).first;
    this->tau = _sdf->Get<double>("tau", 1.5).first;
    this->rng.seed(_sdf->Get<int>("seed", 1).first);
    if (_sdf->HasElement("wind")) {
      auto w = _sdf->Get<math::Vector2d>("wind");
      this->wind.Set(w.X(), w.Y(), 0);
    }
    this->drag = _sdf->Get<double>("drag", 0.0).first;
    auto el = const_cast<sdf::Element *>(_sdf.get());
    if (el->HasElement("zone")) {
      for (auto z = el->GetElement("zone"); z; z = z->GetNextElement("zone")) {
        std::istringstream ss(z->Get<std::string>());
        Zone zn;
        ss >> zn.lo[0] >> zn.hi[0] >> zn.lo[1] >> zn.hi[1] >> zn.lo[2] >> zn.hi[2] >> zn.w[0] >> zn.w[1];
        this->zones.push_back(zn);
      }
    }
    this->model = model;
  }

  void PreUpdate(const UpdateInfo &_info, EntityComponentManager &_ecm) override {
    if (_info.paused) return;
    if (this->link == kNullEntity) {
      // scoped name, e.g. iris_with_standoffs::base_link inside the merged ap_quad model
      auto ents = entitiesFromScopedName(this->linkName, _ecm, this->model.Entity());
      if (ents.empty()) return;
      this->link = *ents.begin();
      Link(this->link).EnableVelocityChecks(_ecm, true);
    }
    const double dt = std::chrono::duration<double>(_info.dt).count();
    if (dt <= 0) return;
    // exact discretisation of dx = -x/tau dt + sigma*sqrt(2/tau) dW
    const double a = std::exp(-dt / this->tau);
    const double b = std::sqrt(1 - a * a);
    std::normal_distribution<double> n(0.0, 1.0);
    this->f.X(a * this->f.X() + b * this->stdXY * n(this->rng));
    this->f.Y(a * this->f.Y() + b * this->stdXY * n(this->rng));
    this->f.Z(a * this->f.Z() + b * this->stdZ * n(this->rng));
    math::Vector3d total = this->f;
    if (this->drag > 0) {
      Link L(this->link);
      auto pose = L.WorldPose(_ecm);
      auto vel = L.WorldLinearVelocity(_ecm);
      math::Vector3d w = this->wind;
      if (pose) {
        const auto &p = pose->Pos();
        for (const auto &z : this->zones)
          if (p.X() > z.lo[0] && p.X() < z.hi[0] && p.Y() > z.lo[1] && p.Y() < z.hi[1] &&
              p.Z() > z.lo[2] && p.Z() < z.hi[2])
            w += math::Vector3d(z.w[0], z.w[1], 0);
      }
      math::Vector3d va = w - (vel ? *vel : math::Vector3d::Zero);
      total += this->drag * va.Length() * va;
    }
    Link(this->link).AddWorldForce(_ecm, total);
  }

 private:
  Model model{kNullEntity};
  Entity link{kNullEntity};
  std::string linkName;
  double stdXY{0.6}, stdZ{0.2}, tau{1.5};
  std::mt19937 rng;
  math::Vector3d f{0, 0, 0};
  math::Vector3d wind{0, 0, 0};
  double drag{0.0};
  struct Zone { double lo[3], hi[3], w[2]; };
  std::vector<Zone> zones;
};
}  // namespace gz::sim::systems

GZ_ADD_PLUGIN(gz::sim::systems::GustForce, gz::sim::System,
              gz::sim::systems::GustForce::ISystemConfigure,
              gz::sim::systems::GustForce::ISystemPreUpdate)
// gz-sim puts systems in an inline namespace (gz::sim::v8), so the registered name is
// gz::sim::v8::systems::GustForce; without this alias the SDF name below does not load (it did
// not, silently, in the 2026-11-21 batches: those ran without gusts).
GZ_ADD_PLUGIN_ALIAS(gz::sim::systems::GustForce, "gz::sim::systems::GustForce")
