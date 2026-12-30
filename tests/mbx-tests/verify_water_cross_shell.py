"""Exercise the production 10–14 Å shell with a small standalone C++20 fixture.

Run this file directly with Python. Set CXX to the C++ compiler if necessary.
No GPU, MBX library or MOF-303 coordinates are needed.
"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

struct Vec {
  double x{}, y{}, z{};
  Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
};
struct Atom { Vec position; int type{}; double scalingVDW{1.}; };
struct SimulationBox {
  struct { double ax=24, ay=0, az=0, bx=-4, by=25, bz=0, cx=3, cy=4, cz=26; } cell;
  double volume = 24*25*26;
  Vec perpendicularWidths() const { return {23,24,26}; }
};
struct VDWParameters {
  enum class Type { LennardJones, None };
  Type type=Type::LennardJones;
  double shift{};
  Vec parameters{};
};
struct ForceField {
  enum class TruncationMethod {Truncated, Shifted};
  TruncationMethod truncationMethod=TruncationMethod::Truncated;
  double cutOffFrameworkVDW=10;
  bool cutOffFrameworkVDWAutomatic=false;
  std::vector<int> orientationRows;
  std::size_t numberOfPseudoAtoms=4;
  std::array<bool,16> tailCorrections{};
  struct Pseudo { int atomicNumber; };
  std::array<Pseudo,4> pseudoAtoms{{{8},{1},{13},{6}}};
  VDWParameters pairs[4][4];
  const VDWParameters& operator()(int a,int b)const { return pairs[a][b]; }
};
struct System {
  ForceField forceField;
  SimulationBox simulationBox;
  bool framework=true;
  struct Topology {int mdSteps=4;} topology;
  const Topology* uffHost=&topology;
  struct { bool doTMMC=true,joint=false; int minMacrostate=0,maxMacrostate=0;
           bool lambdaChain()const{return false;} } tmmc;
  struct Component {
    std::string_view name="h2o";
    bool rigid=true, hasFractionalMolecule=false;
    std::array<Atom,3> atoms{{{{},0},{{},1},{{},1}}};
  };
  std::array<Component,1> components;
  std::array<Atom,2> host{{{{},2},{{1,1,1},3}}};
  std::span<const Atom> spanOfFrameworkAtoms() const {return host;}
};
#include "water_cross_shell.inc"

template<class F> void mustReject(F f) {
  try {f();} catch(const std::invalid_argument&){return;}
  throw std::logic_error("Invalid shell input accepted");
}

double reference(const System& s, Vec d) {
  // Independent direct sum, including multiple images of a single framework site.
  double total=0;
  const auto& c=s.simulationBox.cell;
  for (const auto& h:s.host) {
    Vec p=d-h.position;
    const auto& q=s.forceField(0,h.type).parameters;
    for(int i=-4;i<=4;++i)for(int j=-4;j<=4;++j)for(int k=-4;k<=4;++k) {
      const double x=p.x-i*c.ax-j*c.bx-k*c.cx,y=p.y-j*c.by-k*c.cy,z=p.z-k*c.cz;
      const double r=std::sqrt(x*x+y*y+z*z);
      if(r>=10 && r<14)total+=4*q.x*(std::pow(q.y/r,12)-std::pow(q.y/r,6));
    }
  }
  return total;
}
int main(int argc, char**) {
  if(argc==2) {mustReject([]{(void)useWaterCrossShell();});return 0;}
  assert(useWaterCrossShell()==(std::getenv("RASPA_MOF303_CROSS_LJ_CUTOFF")!=nullptr));
  System s;
  auto& ff=s.forceField;
  ff.pairs[0][2].parameters={141,3.58,0};
  auto water=s.components[0].atoms;
  WaterCrossShell shell(s);
  shell.validatePairs();
  assert(shell.energy({})==0 && shell.tailPerWater()==0);
  mustReject([&]{shell.energy(std::span<const Atom>(water).first(1));});
  // Lower boundary included, upper boundary excluded, half-box has two images.
  for(double x:{9.99,10.,12.,14.,14.01}) {
    water[0].position={x,0,0};
    assert(std::abs(reference(s,water[0].position)-shell.energy(water))<1.e-11);
  }
  ff.pairs[0][3].parameters={57,3.53,0};
  ff.tailCorrections[2]=true;
  const double t=16*std::numbers::pi*141*(std::pow(3.58,12)/(9*std::pow(14.,9))-
                 std::pow(3.58,6)/(3*std::pow(14.,3)))/s.simulationBox.volume;
  assert(std::abs(shell.tailPerWater()-t)<1.e-13);
  // A production sample already contains the 10 A tail. Check that the shell
  // replaces that tail and agrees with the MC endpoint, which starts without it.
  const double t10=16*std::numbers::pi*141*(std::pow(3.58,12)/(9*std::pow(10.,9))-
                   std::pow(3.58,6)/(3*std::pow(10.,3)))/s.simulationBox.volume;
  double emptyCore=0., emptyTail=t10;
  shell.applyToCore({},emptyCore,emptyTail);
  assert(emptyCore==0. && emptyTail==0.);
  water[0].position={11.,0.,0.};
  double noTailCore=5., noTail=t10;
  ff.tailCorrections[2]=false;
  shell.applyToCore(water,noTailCore,noTail);
  assert(noTail==0. && std::abs(noTailCore-5.-reference(s,water[0].position))<1.e-11);
  ff.tailCorrections[2]=true;
  std::mt19937 rng(1301);
  std::uniform_real_distribution<double> dist(-48.,48.);
  for(int i=0;i<1000;++i) {
    water[0].position={dist(rng),dist(rng),dist(rng)};
    const double ref=reference(s,water[0].position);
    assert(std::abs(shell.energy(water)-ref)<1.e-11);
    const auto& c=s.simulationBox.cell;
    auto other=water;
    other[0].position=other[0].position-Vec{c.cx,c.cy,c.cz};
    std::vector<Atom> both(water.begin(),water.end());
    both.insert(both.end(),other.begin(),other.end());
    assert(std::abs(shell.energy(both)-shell.energy(water)-ref)<1.e-11);
    double endpoint=5., sample=5., endpointTail=0., sampleTail=2*t10;
    shell.applyToCore(both,endpoint,endpointTail);
    shell.applyToCore(both,sample,sampleTail);
    assert(sample==endpoint && sampleTail==endpointTail);
    assert(std::abs(sample-5.-2*ref)<1.e-11 && std::abs(sampleTail-2*t)<1.e-13);
  }
  ff.pairs[1][2].parameters.x=1.;
  mustReject([&]{shell.validatePairs();});
  ff.pairs[1][2].parameters.x=0.;
  ff.pairs[0][2].shift=.01;
  mustReject([&]{shell.validatePairs();});
  ff.pairs[0][2].shift=0.;
  s.tmmc.maxMacrostate=1;
  mustReject([&]{(void)WaterCrossShell(s);});
  s.tmmc.maxMacrostate=0;s.tmmc.doTMMC=false;
  mustReject([&]{(void)WaterCrossShell(s);});
  s.tmmc.doTMMC=true;s.uffHost=nullptr;
  mustReject([&]{(void)WaterCrossShell(s);});
}
"""


class WaterCrossShellTest(unittest.TestCase):
    def test_periodic_images_and_tail(self):
        compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("cl")
        if not compiler:
            self.skipTest("A C++20 compiler is required")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "shell.cpp"
            source.write_text(SOURCE, encoding="utf-8")
            exe = Path(tmp) / ("shell.exe" if os.name == "nt" else "shell")
            include = str(ROOT / "src" / "raspakit" / "mbx")
            if Path(compiler).stem.lower() == "cl":
                args = [compiler, "/nologo", "/EHsc", "/std:c++20", "/I" + include, str(source), "/Fe" + str(exe)]
            else:
                args = [compiler, "-std=c++20", "-I", include, str(source), "-o", str(exe)]
            subprocess.run(args, check=True, cwd=tmp)
            key = "RASPA_MOF303_CROSS_LJ_CUTOFF"
            env = os.environ.copy()
            env.pop(key, None)
            subprocess.run([str(exe)], check=True, cwd=tmp, env=env)
            subprocess.run([str(exe)], check=True, cwd=tmp, env={**env, key: "14"})
            subprocess.run([str(exe), "reject"], check=True, cwd=tmp, env={**env, key: "16"})


if __name__ == "__main__":
    unittest.main()
