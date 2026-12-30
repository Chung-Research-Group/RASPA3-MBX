module;

module frenkel_ladd_cif;

import std;

import double3;
import double3x3;
import finite_value;
import frenkel_ladd_forcefield;
import int3;
import json;
import skelement;
import skrotationmatrix;
import skseitzmatrix;
import skspacegroup;
import stringutils;

namespace FrenkelLadd
{
const std::map<std::string, FLUff4MofAtomParams>& builtinUff4MofDatabase()
{
  // Complete UFF (Rappe et al., JACS 1992, 114, 10024) + UFF4MOF I (Addicoat et al., JCTC 2014, 10, 880) +
  // UFF4MOF II (Coupry et al., JCTC 2016, 12, 5215) parameter table (221 unique atom types).
  static const std::map<std::string, FLUff4MofAtomParams> kDb = {
      {"Du", {0.01, 180.0, 0.4, 5000.0, 12.0, 10.0, 0.0, 0.0, 9.66, 14.92, 0.7}},
      {"H_", {0.354, 180.0, 2.886, 0.044, 12.0, 0.712, 0.0, 0.0, 4.528, 6.9452, 0.371}},
      {"H_b", {0.46, 83.5, 2.886, 0.044, 12.0, 0.712, 0.0, 0.0, 4.528, 6.9452, 0.371}},
      {"He4+4", {0.849, 90.0, 2.362, 0.056, 15.24, 0.098, 0.0, 0.0, 9.66, 14.92, 1.3}},
      {"Li", {1.336, 180.0, 2.451, 0.025, 12.0, 1.026, 0.0, 2.0, 3.006, 2.386, 1.557}},
      {"Be3+2", {1.074, 109.47, 2.745, 0.085, 12.0, 1.565, 0.0, 2.0, 4.877, 4.443, 1.24}},
      {"B_3", {0.838, 109.47, 4.083, 0.18, 12.052, 1.755, 0.0, 2.0, 5.11, 4.75, 0.822}},
      {"B_2", {0.828, 120.0, 4.083, 0.18, 12.052, 1.755, 0.0, 2.0, 5.11, 4.75, 0.822}},
      {"C_3", {0.757, 109.47, 3.851, 0.105, 12.73, 1.912, 2.119, 2.0, 5.343, 5.063, 0.759}},
      {"C_R", {0.729, 120.0, 3.851, 0.105, 12.73, 1.912, 0.0, 2.0, 5.343, 5.063, 0.759}},
      {"C_2", {0.732, 120.0, 3.851, 0.105, 12.73, 1.912, 0.0, 2.0, 5.343, 5.063, 0.759}},
      {"C_1", {0.706, 180.0, 3.851, 0.105, 12.73, 1.912, 0.0, 2.0, 5.343, 5.063, 0.759}},
      {"N_3", {0.7, 106.7, 3.66, 0.069, 13.407, 2.544, 0.45, 2.0, 6.899, 5.88, 0.715}},
      {"N_R", {0.699, 120.0, 3.66, 0.069, 13.407, 2.544, 0.0, 2.0, 6.899, 5.88, 0.715}},
      {"N_2", {0.685, 111.2, 3.66, 0.069, 13.407, 2.544, 0.0, 2.0, 6.899, 5.88, 0.715}},
      {"N_1", {0.656, 180.0, 3.66, 0.069, 13.407, 2.544, 0.0, 2.0, 6.899, 5.88, 0.715}},
      {"O_3", {0.658, 104.51, 3.5, 0.06, 14.085, 2.3, 0.018, 2.0, 8.741, 6.682, 0.669}},
      {"O_3_z", {0.528, 146.0, 3.5, 0.06, 14.085, 2.3, 0.018, 2.0, 8.741, 6.682, 0.669}},
      {"O_3_M", {0.658, 109.47, 3.5, 0.06, 14.085, 2.3, 0.018, 2.0, 8.741, 6.682, 0.669}},
      {"O_R", {0.68, 110.0, 3.5, 0.06, 14.085, 2.3, 0.0, 2.0, 8.741, 6.682, 0.669}},
      {"O_2", {0.634, 120.0, 3.5, 0.06, 14.085, 2.3, 0.0, 2.0, 8.741, 6.682, 0.669}},
      {"O_1", {0.639, 180.0, 3.5, 0.06, 14.085, 2.3, 0.0, 2.0, 8.741, 6.682, 0.669}},
      {"F_", {0.668, 180.0, 3.364, 0.05, 14.762, 1.735, 0.0, 2.0, 10.874, 7.474, 0.706}},
      {"Ne4+4", {0.92, 90.0, 3.243, 0.042, 15.44, 0.194, 0.0, 2.0, 11.04, 10.55, 1.768}},
      {"Na", {1.539, 180.0, 2.983, 0.03, 12.0, 1.081, 0.0, 1.25, 2.843, 2.296, 2.085}},
      {"Mg3+2", {1.421, 109.47, 3.021, 0.111, 12.0, 1.787, 0.0, 1.25, 3.951, 3.693, 1.5}},
      {"Mg6", {1.421, 90.0, 3.021, 0.111, 12.0, 1.787, 0.0, 1.25, 3.951, 3.693, 1.5}},
      {"Al3", {1.244, 109.47, 4.499, 0.505, 11.278, 1.792, 0.0, 1.25, 4.06, 3.59, 1.201}},
      {"Si3", {1.117, 109.47, 4.295, 0.402, 12.175, 2.323, 1.225, 1.25, 4.168, 3.487, 1.176}},
      {"P_3+3", {1.101, 93.8, 4.147, 0.305, 13.072, 2.863, 2.4, 1.25, 5.463, 4.0, 1.102}},
      {"P_3+5", {1.056, 109.47, 4.147, 0.305, 13.072, 2.863, 2.4, 1.25, 5.463, 4.0, 1.102}},
      {"P_3+q", {1.056, 109.47, 4.147, 0.305, 13.072, 2.863, 2.4, 1.25, 5.463, 4.0, 1.102}},
      {"S_3+2", {1.064, 92.1, 4.035, 0.274, 13.969, 2.703, 0.484, 1.25, 6.928, 4.486, 1.047}},
      {"S_3+4", {1.049, 103.2, 4.035, 0.274, 13.969, 2.703, 0.484, 1.25, 6.928, 4.486, 1.047}},
      {"S_3+6", {1.027, 109.47, 4.035, 0.274, 13.969, 2.703, 0.484, 1.25, 6.928, 4.486, 1.047}},
      {"S_R", {1.077, 92.2, 4.035, 0.274, 13.969, 2.703, 0.0, 1.25, 6.928, 4.486, 1.047}},
      {"S_2", {0.854, 120.0, 4.035, 0.274, 13.969, 2.703, 0.0, 1.25, 6.928, 4.486, 1.047}},
      {"Cl", {1.044, 180.0, 3.947, 0.227, 14.866, 2.348, 0.0, 1.25, 8.564, 4.946, 0.994}},
      {"Ar4+4", {1.032, 90.0, 3.868, 0.185, 15.763, 0.3, 0.0, 1.25, 9.465, 6.355, 2.108}},
      {"K_", {1.953, 180.0, 3.812, 0.035, 12.0, 1.165, 0.0, 0.7, 2.421, 1.92, 2.586}},
      {"Ca6+2", {1.761, 90.0, 3.399, 0.238, 12.0, 2.141, 0.0, 0.7, 3.231, 2.88, 2.0}},
      {"Sc3+3", {1.513, 109.47, 3.295, 0.019, 12.0, 2.592, 0.0, 0.7, 3.395, 3.08, 1.75}},
      {"Ti3+4", {1.412, 109.47, 3.175, 0.017, 12.0, 2.659, 0.0, 0.7, 3.47, 3.38, 1.607}},
      {"Ti6+4", {1.412, 90.0, 3.175, 0.017, 12.0, 2.659, 0.0, 0.7, 3.47, 3.38, 1.607}},
      {"V_3+5", {1.402, 109.47, 3.144, 0.016, 12.0, 2.679, 0.0, 0.7, 3.65, 3.41, 1.47}},
      {"Cr6+3", {1.345, 90.0, 3.023, 0.015, 12.0, 2.463, 0.0, 0.7, 3.415, 3.865, 1.402}},
      {"Mn6+2", {1.382, 90.0, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Fe3+2", {1.27, 109.47, 2.912, 0.013, 12.0, 2.43, 0.0, 0.7, 3.76, 4.14, 1.393}},
      {"Fe6+2", {1.335, 90.0, 2.912, 0.013, 12.0, 2.43, 0.0, 0.7, 3.76, 4.14, 1.393}},
      {"Co6+3", {1.241, 90.0, 2.872, 0.014, 12.0, 2.43, 0.0, 0.7, 4.105, 4.175, 1.406}},
      {"Ni4+2", {1.164, 90.0, 2.834, 0.015, 12.0, 2.43, 0.0, 0.7, 4.465, 4.205, 1.398}},
      {"Cu3+1", {1.302, 109.47, 3.495, 0.005, 12.0, 1.756, 0.0, 0.7, 4.2, 4.22, 1.434}},
      {"Zn3+2", {1.193, 109.47, 2.763, 0.124, 12.0, 1.308, 0.0, 0.7, 5.106, 4.285, 1.4}},
      {"Ga3+3", {1.26, 109.47, 4.383, 0.415, 11.0, 1.821, 0.0, 0.7, 3.641, 3.16, 1.211}},
      {"Ge3", {1.197, 109.47, 4.28, 0.379, 12.0, 2.789, 0.701, 0.7, 4.051, 3.438, 1.189}},
      {"As3+3", {1.211, 92.1, 4.23, 0.309, 13.0, 2.864, 1.5, 0.7, 5.188, 3.809, 1.204}},
      {"Se3+2", {1.19, 90.6, 4.205, 0.291, 14.0, 2.764, 0.335, 0.7, 6.428, 4.131, 1.224}},
      {"Br", {1.192, 180.0, 4.189, 0.251, 15.0, 2.519, 0.0, 0.7, 7.79, 4.425, 1.141}},
      {"Kr4+4", {1.147, 90.0, 4.141, 0.22, 16.0, 0.452, 0.0, 0.7, 8.505, 5.715, 2.27}},
      {"Rb", {2.26, 180.0, 4.114, 0.04, 12.0, 1.592, 0.0, 0.2, 2.331, 1.846, 2.77}},
      {"Sr6+2", {2.052, 90.0, 3.641, 0.235, 12.0, 2.449, 0.0, 0.2, 3.024, 2.44, 2.415}},
      {"Y_3+3", {1.698, 109.47, 3.345, 0.072, 12.0, 3.257, 0.0, 0.2, 3.83, 2.81, 1.998}},
      {"Zr3+4", {1.564, 109.47, 3.124, 0.069, 12.0, 3.667, 0.0, 0.2, 3.4, 3.55, 1.758}},
      {"Nb3+5", {1.473, 109.47, 3.165, 0.059, 12.0, 3.618, 0.0, 0.2, 3.55, 3.38, 1.603}},
      {"Mo6+6", {1.467, 90.0, 3.052, 0.056, 12.0, 3.4, 0.0, 0.2, 3.465, 3.755, 1.53}},
      {"Mo3+6", {1.484, 109.47, 3.052, 0.056, 12.0, 3.4, 0.0, 0.2, 3.465, 3.755, 1.53}},
      {"Tc6+5", {1.322, 90.0, 2.998, 0.048, 12.0, 3.4, 0.0, 0.2, 3.29, 3.99, 1.5}},
      {"Ru6+2", {1.478, 90.0, 2.963, 0.056, 12.0, 3.4, 0.0, 0.2, 3.575, 4.015, 1.5}},
      {"Rh6+3", {1.332, 90.0, 2.929, 0.053, 12.0, 3.5, 0.0, 0.2, 3.975, 4.005, 1.509}},
      {"Pd4+2", {1.338, 90.0, 2.899, 0.048, 12.0, 3.21, 0.0, 0.2, 4.32, 4.0, 1.544}},
      {"Ag1+1", {1.386, 180.0, 3.148, 0.036, 12.0, 1.956, 0.0, 0.2, 4.436, 3.134, 1.622}},
      {"Cd3+2", {1.403, 109.47, 2.848, 0.228, 12.0, 1.65, 0.0, 0.2, 5.034, 3.957, 1.6}},
      {"In3+3", {1.459, 109.47, 4.463, 0.599, 11.0, 2.07, 0.0, 0.2, 3.506, 2.896, 1.404}},
      {"Sn3", {1.398, 109.47, 4.392, 0.567, 12.0, 2.961, 0.199, 0.2, 3.987, 3.124, 1.354}},
      {"Sb3+3", {1.407, 91.6, 4.42, 0.449, 13.0, 2.704, 1.1, 0.2, 4.899, 3.342, 1.404}},
      {"Te3+2", {1.386, 90.25, 4.47, 0.398, 14.0, 2.882, 0.3, 0.2, 5.816, 3.526, 1.38}},
      {"I_", {1.382, 180.0, 4.5, 0.339, 15.0, 2.65, 0.0, 0.2, 6.822, 3.762, 1.333}},
      {"Xe4+4", {1.267, 90.0, 4.404, 0.332, 12.0, 0.556, 0.0, 0.2, 7.595, 4.975, 2.459}},
      {"Cs", {2.57, 180.0, 4.517, 0.045, 12.0, 1.573, 0.0, 0.1, 2.183, 1.711, 2.984}},
      {"Ba6+2", {2.277, 90.0, 3.703, 0.364, 12.0, 2.727, 0.0, 0.1, 2.814, 2.396, 2.442}},
      {"La3+3", {1.943, 109.47, 3.522, 0.017, 12.0, 3.3, 0.0, 0.1, 2.8355, 2.7415, 2.071}},
      {"Ce6+3", {1.841, 90.0, 3.556, 0.013, 12.0, 3.3, 0.0, 0.1, 2.774, 2.692, 1.925}},
      {"Pr6+3", {1.823, 90.0, 3.606, 0.01, 12.0, 3.3, 0.0, 0.1, 2.858, 2.564, 2.007}},
      {"Nd6+3", {1.816, 90.0, 3.575, 0.01, 12.0, 3.3, 0.0, 0.1, 2.8685, 2.6205, 2.007}},
      {"Pm6+3", {1.801, 90.0, 3.547, 0.009, 12.0, 3.3, 0.0, 0.1, 2.881, 2.673, 2.0}},
      {"Sm6+3", {1.78, 90.0, 3.52, 0.008, 12.0, 3.3, 0.0, 0.1, 2.9115, 2.7195, 1.978}},
      {"Eu6+3", {1.771, 90.0, 3.493, 0.008, 12.0, 3.3, 0.0, 0.1, 2.8785, 2.7875, 2.227}},
      {"Gd6+3", {1.735, 90.0, 3.368, 0.009, 12.0, 3.3, 0.0, 0.1, 3.1665, 2.9745, 1.968}},
      {"Tb6+3", {1.732, 90.0, 3.451, 0.007, 12.0, 3.3, 0.0, 0.1, 3.018, 2.834, 1.954}},
      {"Dy6+3", {1.71, 90.0, 3.428, 0.007, 12.0, 3.3, 0.0, 0.1, 3.0555, 2.8715, 1.934}},
      {"Ho6+3", {1.696, 90.0, 3.409, 0.007, 12.0, 3.416, 0.0, 0.1, 3.127, 2.891, 1.925}},
      {"Er6+3", {1.673, 90.0, 3.391, 0.007, 12.0, 3.3, 0.0, 0.1, 3.1865, 2.9145, 1.915}},
      {"Tm6+3", {1.66, 90.0, 3.374, 0.006, 12.0, 3.3, 0.0, 0.1, 3.2514, 2.9329, 2.0}},
      {"Yb6+3", {1.637, 90.0, 3.355, 0.228, 12.0, 2.618, 0.0, 0.1, 3.2889, 2.965, 2.158}},
      {"Lu6+3", {1.671, 90.0, 3.64, 0.041, 12.0, 3.271, 0.0, 0.1, 2.9629, 2.4629, 1.896}},
      {"Hf3+4", {1.611, 109.47, 3.141, 0.072, 12.0, 3.921, 0.0, 0.1, 3.7, 3.4, 1.759}},
      {"Ta3+5", {1.511, 109.47, 3.17, 0.081, 12.0, 4.075, 0.0, 0.1, 5.1, 2.85, 1.605}},
      {"W_6+6", {1.392, 90.0, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"W_3+4", {1.526, 109.47, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"W_3+6", {1.38, 109.47, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"Re6+5", {1.372, 90.0, 2.954, 0.066, 12.0, 3.7, 0.0, 0.1, 3.96, 3.92, 1.6}},
      {"Re3+7", {1.314, 109.47, 2.954, 0.066, 12.0, 3.7, 0.0, 0.1, 3.96, 3.92, 1.6}},
      {"Os6+6", {1.372, 90.0, 3.12, 0.037, 12.0, 3.7, 0.0, 0.1, 5.14, 3.63, 1.7}},
      {"Ir6+3", {1.371, 90.0, 2.84, 0.073, 12.0, 3.731, 0.0, 0.1, 5.0, 4.0, 1.866}},
      {"Pt4+2", {1.125, 90.0, 2.754, 0.08, 12.0, 3.382, 0.0, 0.1, 4.79, 4.43, 1.557}},
      {"Au4+3", {1.262, 90.0, 3.293, 0.039, 12.0, 2.625, 0.0, 0.1, 4.894, 2.586, 1.618}},
      {"Hg1+2", {1.34, 180.0, 2.705, 0.385, 12.0, 1.75, 0.0, 0.1, 6.27, 4.16, 1.6}},
      {"Tl3+3", {1.518, 120.0, 4.347, 0.68, 11.0, 2.068, 0.0, 0.1, 3.2, 2.9, 1.53}},
      {"Pb3", {1.459, 109.47, 4.297, 0.663, 12.0, 2.846, 0.1, 0.1, 3.9, 3.53, 1.444}},
      {"Bi3+3", {1.512, 90.0, 4.37, 0.518, 13.0, 2.47, 1.0, 0.1, 4.69, 3.74, 1.514}},
      {"Po3+2", {1.5, 90.0, 4.709, 0.325, 14.0, 2.33, 0.3, 0.1, 4.21, 4.21, 1.48}},
      {"At", {1.545, 180.0, 4.75, 0.284, 15.0, 2.24, 0.0, 0.1, 4.75, 4.75, 1.47}},
      {"Rn4+4", {1.42, 90.0, 4.765, 0.248, 16.0, 0.583, 0.0, 0.1, 5.37, 5.37, 2.2}},
      {"Fr", {2.88, 180.0, 4.9, 0.05, 12.0, 1.847, 0.0, 0.0, 2.0, 2.0, 2.3}},
      {"Ra6+2", {2.512, 90.0, 3.677, 0.404, 12.0, 2.92, 0.0, 0.0, 2.843, 2.434, 2.2}},
      {"Ac6+3", {1.983, 90.0, 3.478, 0.033, 12.0, 3.9, 0.0, 0.0, 2.835, 2.835, 2.108}},
      {"Th6+4", {1.721, 90.0, 3.396, 0.026, 12.0, 4.202, 0.0, 0.0, 3.175, 2.905, 2.018}},
      {"Pa6+4", {1.711, 90.0, 3.424, 0.022, 12.0, 3.9, 0.0, 0.0, 2.985, 2.905, 1.8}},
      {"U_6+4", {1.684, 90.0, 3.395, 0.022, 12.0, 3.9, 0.0, 0.0, 3.341, 2.853, 1.713}},
      {"Np6+4", {1.666, 90.0, 3.424, 0.019, 12.0, 3.9, 0.0, 0.0, 3.549, 2.717, 1.8}},
      {"Pu6+4", {1.657, 90.0, 3.424, 0.016, 12.0, 3.9, 0.0, 0.0, 3.243, 2.819, 1.84}},
      {"Am6+4", {1.66, 90.0, 3.381, 0.014, 12.0, 3.9, 0.0, 0.0, 2.9895, 3.0035, 1.942}},
      {"Cm6+3", {1.801, 90.0, 3.326, 0.013, 12.0, 3.9, 0.0, 0.0, 2.8315, 3.1895, 1.9}},
      {"Bk6+3", {1.761, 90.0, 3.339, 0.013, 12.0, 3.9, 0.0, 0.0, 3.1935, 3.0355, 1.9}},
      {"Cf6+3", {1.75, 90.0, 3.313, 0.013, 12.0, 3.9, 0.0, 0.0, 3.197, 3.101, 1.9}},
      {"Es6+3", {1.724, 90.0, 3.299, 0.012, 12.0, 3.9, 0.0, 0.0, 3.333, 3.089, 1.9}},
      {"Fm6+3", {1.712, 90.0, 3.286, 0.012, 12.0, 3.9, 0.0, 0.0, 3.4, 3.1, 1.9}},
      {"Md6+3", {1.689, 90.0, 3.274, 0.011, 12.0, 3.9, 0.0, 0.0, 3.47, 3.11, 1.9}},
      {"No6+3", {1.679, 90.0, 3.248, 0.011, 12.0, 3.9, 0.0, 0.0, 3.475, 3.175, 1.9}},
      {"Lw6+3", {1.698, 90.0, 3.236, 0.011, 12.0, 3.9, 0.0, 0.0, 3.5, 3.2, 1.9}},
      // Addicoat et al. 2014 (UFF4MOF I)
      {"O_3_f", {0.634, 109.47, 3.5, 0.06, 14.085, 2.3, 0.018, 2.0, 8.741, 6.682, 0.669}},
      {"O_2_z", {0.528, 120.0, 3.5, 0.06, 14.085, 2.3, 0.0, 2.0, 8.741, 6.682, 0.669}},
      {"Al6+3", {1.22, 90.0, 4.499, 0.505, 11.278, 1.792, 0.0, 1.25, 4.06, 3.59, 1.201}},
      {"Sc6+3", {1.44, 90.0, 3.295, 0.019, 12.0, 2.595, 0.0, 0.7, 3.395, 3.08, 1.75}},
      {"Ti4+2", {1.38, 90.0, 3.175, 0.017, 12.0, 2.659, 0.0, 0.7, 3.47, 3.38, 1.607}},
      {"V_4+2", {1.18, 90.0, 3.144, 0.016, 12.0, 2.679, 0.0, 0.7, 3.65, 3.41, 1.47}},
      {"V_6+3", {1.30, 90.0, 3.144, 0.016, 12.0, 2.679, 0.0, 0.7, 3.65, 3.41, 1.47}},
      {"Cr4+2", {1.10, 90.0, 3.023, 0.015, 12.0, 2.463, 0.0, 0.7, 3.415, 3.865, 1.402}},
      {"Cr6f3", {1.28, 90.0, 3.023, 0.015, 12.0, 2.463, 0.0, 0.7, 3.415, 3.865, 1.402}},
      {"Mn6+3", {1.34, 90.0, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Mn4+2", {1.26, 90.0, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Fe6+3", {1.32, 90.0, 2.912, 0.013, 12.0, 2.43, 0.0, 0.7, 3.76, 4.14, 1.393}},
      {"Fe4+2", {1.10, 90.0, 2.912, 0.013, 12.0, 2.43, 0.0, 0.7, 3.76, 4.14, 1.393}},
      {"Co3+2", {1.24, 109.47, 2.872, 0.014, 12.0, 1.308, 0.0, 0.7, 4.105, 4.175, 1.406}},
      {"Co4+2", {1.16, 90.0, 2.872, 0.014, 12.0, 1.308, 0.0, 0.7, 4.105, 4.175, 1.406}},
      {"Cu4+2", {1.28, 90.0, 3.495, 0.005, 12.0, 2.43, 0.0, 0.7, 4.2, 4.22, 1.434}},
      {"Zn4+2", {1.34, 90.0, 2.763, 0.124, 12.0, 1.308, 0.0, 0.7, 5.106, 4.285, 1.4}},
      {"Zn3f2", {1.24, 109.47, 2.763, 0.124, 12.0, 1.308, 0.0, 0.7, 5.106, 4.285, 1.4}},
      // Coupry et al. 2016 (UFF4MOF II)
      {"Li3f2", {1.28, 109.47, 2.451, 0.025, 12.0, 1.026, 0.0, 2.0, 3.006, 2.386, 1.557}},
      {"Na3f2", {1.623, 109.47, 2.983, 0.03, 12.0, 1.081, 0.0, 1.25, 2.843, 2.296, 2.085}},
      {"Na4f2", {1.79, 90.0, 2.983, 0.03, 12.0, 1.081, 0.0, 1.25, 2.843, 2.296, 2.085}},
      {"Mg6f3", {1.525, 90.0, 3.021, 0.111, 12.0, 1.787, 0.0, 1.25, 3.951, 3.693, 1.5}},
      {"Al3f2", {1.28, 109.47, 4.499, 0.505, 11.278, 1.792, 0.0, 1.25, 4.06, 3.59, 1.201}},
      {"K_3f2", {2.38, 109.47, 3.812, 0.035, 12.0, 1.165, 0.0, 0.7, 2.421, 1.92, 2.586}},
      {"K_4f2", {2.01, 90.0, 3.812, 0.035, 12.0, 1.165, 0.0, 0.7, 2.421, 1.92, 2.586}},
      {"Ca3f2", {1.705, 109.47, 3.399, 0.238, 12.0, 2.141, 0.0, 0.7, 3.231, 2.88, 2.0}},
      {"V_3f2", {1.12, 109.47, 3.144, 0.016, 12.0, 2.679, 0.0, 0.7, 3.65, 3.41, 1.47}},
      {"Mn1f1", {1.38, 180.0, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Mn3f2", {1.18, 109.47, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Mn8f4", {1.52, 109.47, 2.961, 0.013, 12.0, 2.43, 0.0, 0.7, 3.325, 4.105, 1.533}},
      {"Co1f1", {1.28, 180.0, 2.872, 0.014, 12.0, 2.43, 0.0, 0.7, 4.105, 4.175, 1.406}},
      {"Cu1f1", {1.24, 180.0, 3.495, 0.005, 12.0, 1.756, 0.0, 0.7, 4.2, 4.22, 1.434}},
      {"Cu2f2", {1.11, 120.0, 3.495, 0.005, 12.0, 1.756, 0.0, 0.7, 4.2, 4.22, 1.434}},
      {"Cu3f2", {1.19, 109.47, 3.495, 0.005, 12.0, 1.756, 0.0, 0.7, 4.2, 4.22, 1.434}},
      {"Zn1f1", {1.30, 180.0, 2.763, 0.124, 12.0, 1.308, 0.0, 0.7, 5.106, 4.285, 1.4}},
      {"Zn2f2", {1.30, 120.0, 2.763, 0.124, 12.0, 1.308, 0.0, 0.7, 5.106, 4.285, 1.4}},
      {"Ga3f2", {1.15, 109.47, 4.383, 0.415, 11.0, 1.821, 0.0, 0.7, 3.641, 3.16, 1.211}},
      {"Ga6f3", {1.48, 90.0, 4.383, 0.415, 11.0, 1.821, 0.0, 0.7, 3.641, 3.16, 1.211}},
      {"Sr8f4", {1.82, 109.47, 3.641, 0.235, 12.0, 2.449, 0.0, 0.2, 3.024, 2.44, 2.415}},
      {"Y_6f3", {1.60, 90.0, 3.345, 0.072, 12.0, 3.257, 0.0, 0.2, 3.83, 2.81, 1.998}},
      {"Y_8f4", {1.68, 109.47, 3.345, 0.072, 12.0, 3.257, 0.0, 0.2, 3.83, 2.81, 1.998}},
      {"Zr8f4", {1.68, 109.47, 3.124, 0.069, 12.0, 3.667, 0.0, 0.2, 3.4, 3.55, 1.758}},
      {"Nb8f4", {1.37, 109.47, 3.165, 0.059, 12.0, 3.618, 0.0, 0.2, 3.55, 3.38, 1.603}},
      {"Mo3f2", {1.24, 109.47, 3.052, 0.056, 12.0, 3.4, 0.0, 0.2, 3.465, 3.755, 1.53}},
      {"Mo4f2", {1.40, 90.0, 3.052, 0.056, 12.0, 3.4, 0.0, 0.2, 3.465, 3.755, 1.53}},
      {"Mo8f4", {1.28, 109.47, 3.052, 0.056, 12.0, 3.4, 0.0, 0.2, 3.465, 3.755, 1.53}},
      {"Tc4f2", {1.32, 90.0, 2.998, 0.048, 12.0, 3.4, 0.0, 0.2, 3.29, 3.99, 1.5}},
      {"Ru4f2", {1.32, 90.0, 2.963, 0.056, 12.0, 3.4, 0.0, 0.2, 3.575, 4.015, 1.5}},
      {"Pd6f3", {1.19, 90.0, 2.899, 0.048, 12.0, 3.21, 0.0, 0.2, 4.32, 4.0, 1.544}},
      {"Ag1f1", {1.22, 180.0, 3.148, 0.036, 12.0, 1.956, 0.0, 0.2, 4.436, 3.134, 1.622}},
      {"Ag2f2", {1.34, 120.0, 3.148, 0.036, 12.0, 1.956, 0.0, 0.2, 4.436, 3.134, 1.622}},
      {"Ag3f2", {1.48, 109.47, 3.148, 0.036, 12.0, 1.956, 0.0, 0.2, 4.436, 3.134, 1.622}},
      {"Ag4f2", {1.51, 90.0, 3.148, 0.036, 12.0, 1.956, 0.0, 0.2, 4.436, 3.134, 1.622}},
      {"Cd1f1", {1.40, 180.0, 2.848, 0.228, 12.0, 1.65, 0.0, 0.2, 5.034, 3.957, 1.6}},
      {"Cd3f2", {1.29, 109.47, 2.848, 0.228, 12.0, 1.65, 0.0, 0.2, 5.034, 3.957, 1.6}},
      {"Cd4f2", {1.46, 90.0, 2.848, 0.228, 12.0, 1.65, 0.0, 0.2, 5.034, 3.957, 1.6}},
      {"Cd8f4", {1.64, 109.47, 2.848, 0.228, 12.0, 1.65, 0.0, 0.2, 5.034, 3.957, 1.6}},
      {"In3f2", {1.33, 109.47, 4.463, 0.599, 11.0, 2.07, 0.0, 0.2, 3.506, 2.896, 1.404}},
      {"In6f3", {1.53, 90.0, 4.463, 0.599, 11.0, 2.07, 0.0, 0.2, 3.506, 2.896, 1.404}},
      {"In8f4", {1.53, 109.47, 4.463, 0.599, 11.0, 2.07, 0.0, 0.2, 3.506, 2.896, 1.404}},
      {"Ba3f2", {2.04, 109.47, 3.703, 0.364, 12.0, 2.727, 0.0, 0.1, 2.814, 2.396, 2.442}},
      {"La8f4", {1.66, 109.47, 3.522, 0.017, 12.0, 3.3, 0.0, 0.1, 2.8355, 2.7415, 2.071}},
      {"Ce8f4", {1.76, 109.47, 3.556, 0.013, 12.0, 3.3, 0.0, 0.1, 2.774, 2.692, 1.925}},
      {"Pr8f4", {1.83, 109.47, 3.606, 0.01, 12.0, 3.3, 0.0, 0.1, 2.858, 2.564, 2.007}},
      {"Nd8f4", {1.78, 109.47, 3.575, 0.01, 12.0, 3.3, 0.0, 0.1, 2.8685, 2.6205, 2.007}},
      {"Sm8f4", {1.78, 109.47, 3.52, 0.008, 12.0, 3.3, 0.0, 0.1, 2.9115, 2.7195, 1.978}},
      {"Eu6f3", {1.60, 90.0, 3.493, 0.008, 12.0, 3.3, 0.0, 0.1, 2.8785, 2.7875, 2.227}},
      {"Eu8f4", {1.74, 109.47, 3.493, 0.008, 12.0, 3.3, 0.0, 0.1, 2.8785, 2.7875, 2.227}},
      {"Gd6f3", {1.55, 90.0, 3.368, 0.009, 12.0, 3.3, 0.0, 0.1, 3.1665, 2.9745, 1.968}},
      {"Gd8f4", {1.70, 109.47, 3.368, 0.009, 12.0, 3.3, 0.0, 0.1, 3.1665, 2.9745, 1.968}},
      {"Tb8f4", {1.64, 109.47, 3.451, 0.007, 12.0, 3.3, 0.0, 0.1, 3.018, 2.834, 1.954}},
      {"Dy6f3", {1.58, 90.0, 3.428, 0.007, 12.0, 3.3, 0.0, 0.1, 3.0555, 2.8715, 1.934}},
      {"Dy8f4", {1.70, 109.47, 3.428, 0.007, 12.0, 3.3, 0.0, 0.1, 3.0555, 2.8715, 1.934}},
      {"Ho8f4", {1.70, 109.47, 3.409, 0.007, 12.0, 3.416, 0.0, 0.1, 3.127, 2.891, 1.925}},
      {"Er8f4", {1.64, 109.47, 3.391, 0.007, 12.0, 3.3, 0.0, 0.1, 3.1865, 2.9145, 1.915}},
      {"Tm8f4", {1.67, 109.47, 3.374, 0.006, 12.0, 3.3, 0.0, 0.1, 3.2514, 2.9329, 2.0}},
      {"Yb6f3", {1.45, 90.0, 3.355, 0.228, 12.0, 2.618, 0.0, 0.1, 3.2889, 2.965, 2.158}},
      {"Yb8f4", {1.62, 109.47, 3.355, 0.228, 12.0, 2.618, 0.0, 0.1, 3.2889, 2.965, 2.158}},
      {"Lu8f4", {1.66, 109.47, 3.64, 0.041, 12.0, 3.271, 0.0, 0.1, 2.9629, 2.4629, 1.896}},
      {"Hf8f4", {1.46, 109.47, 3.141, 0.072, 12.0, 3.921, 0.0, 0.1, 3.7, 3.4, 1.759}},
      {"W_3f2", {1.16, 109.47, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"W_4f2", {1.345, 90.0, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"W_8f4", {1.27, 109.47, 3.069, 0.067, 12.0, 3.7, 0.0, 0.1, 4.63, 3.31, 1.538}},
      {"Re6f3", {1.23, 90.0, 2.954, 0.066, 12.0, 3.7, 0.0, 0.1, 3.96, 3.92, 1.6}},
      {"Os4f2", {1.24, 90.0, 3.12, 0.037, 12.0, 3.7, 0.0, 0.1, 5.14, 3.63, 1.7}},
      {"Au1f1", {1.11, 180.0, 3.293, 0.039, 12.0, 2.625, 0.0, 0.1, 4.894, 2.586, 1.618}},
      {"Hg3f2", {1.248, 109.47, 2.705, 0.385, 12.0, 1.75, 0.0, 0.1, 6.27, 4.16, 1.6}},
      {"Pb4f2", {1.67, 90.0, 4.297, 0.663, 12.0, 2.846, 0.1, 0.1, 3.9, 3.53, 1.444}},
      {"U_6f3", {1.65, 90.0, 3.395, 0.022, 12.0, 3.9, 0.0, 0.0, 3.341, 2.853, 1.713}},
      {"U_8f4", {1.73, 109.47, 3.395, 0.022, 12.0, 3.9, 0.0, 0.0, 3.341, 2.853, 1.713}},
      {"S_3_f", {0.854, 109.47, 4.035, 0.274, 13.969, 2.703, 0.484, 1.25, 6.928, 4.486, 1.047}},
  };
  return kDb;
}

namespace
{
constexpr double kDegToRad = std::numbers::pi / 180.0;

double wrapUnitInterval(double x) noexcept
{
  double f = x - std::floor(x);
  if (f >= 1.0 - 1.0e-14 || f < 0.0)
  {
    f -= std::floor(f);
    if (f >= 1.0 - 1.0e-14) f = 0.0;
  }
  return f;
}

double3 wrapUnitFractional(const double3& s) noexcept
{
  return double3(wrapUnitInterval(s.x), wrapUnitInterval(s.y), wrapUnitInterval(s.z));
}

std::string toLowerAscii(std::string_view sv)
{
  std::string out(sv);
  for (char& ch : out)
  {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

std::string stripCifUncertainty(std::string_view raw)
{
  const std::size_t first = raw.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const std::size_t last = raw.find_last_not_of(" \t\r\n");
  const std::string_view trimmed = raw.substr(first, last - first + 1);
  const std::size_t openParen = trimmed.find('(');
  if (openParen != std::string_view::npos && trimmed.back() == ')')
  {
    return std::string(trimmed.substr(0, openParen));
  }
  return std::string(trimmed);
}

double parseCifDouble(std::string_view raw, std::string_view context)
{
  const std::string clean = stripCifUncertainty(raw);
  if (clean.empty())
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: empty numeric field in {}", context));
  }
  const char* begin = clean.data() + (clean.front() == '+' ? 1 : 0);
  const char* end = clean.data() + clean.size();
  double val = 0.0;
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ptr != end || ec != std::errc{} || !isFiniteValue(val))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: invalid number '{}' in {}", raw, context));
  }
  return val;
}

struct CifLoopTable
{
  std::vector<std::string> tags{};  // lowercased
  std::vector<std::vector<std::string>> rows{};

  [[nodiscard]] std::optional<std::size_t> columnIndex(std::string_view lowerTag) const
  {
    for (std::size_t i = 0; i < this->tags.size(); ++i)
    {
      if (this->tags[i] == lowerTag) return i;
    }
    return std::nullopt;
  }
};

struct ParsedCifDocument
{
  std::string blockName{};
  std::map<std::string, std::string> scalars{};  // lowercased tag -> value
  std::vector<CifLoopTable> loops{};
};

struct CifToken
{
  std::string text{};
  bool wasQuoted{false};
};

std::vector<CifToken> tokenizeCif(std::string_view src)
{
  std::vector<CifToken> tokens;
  const std::size_t n = src.size();
  std::size_t i = 0;
  bool atLineStart = true;

  while (i < n)
  {
    const char c = src[i];
    if (c == '\r' || c == '\n')
    {
      ++i;
      atLineStart = true;
      continue;
    }
    if (c == ' ' || c == '\t')
    {
      ++i;
      continue;
    }
    if (c == '#')
    {
      while (i < n && src[i] != '\r' && src[i] != '\n') ++i;
      continue;
    }
    if (atLineStart && c == ';')
    {
      ++i;
      const std::size_t start = i;
      while (i < n)
      {
        if ((src[i] == '\n' || src[i] == '\r') && i + 1 < n)
        {
          std::size_t nextPos = i + 1;
          if (src[i] == '\r' && src[nextPos] == '\n') ++nextPos;
          if (nextPos < n && src[nextPos] == ';')
          {
            std::string body(src.substr(start, i - start));
            while (!body.empty() && (body.back() == '\r' || body.back() == '\n' || body.back() == ' '))
            {
              body.pop_back();
            }
            tokens.push_back(CifToken{std::move(body), true});
            i = nextPos + 1;
            atLineStart = false;
            break;
          }
        }
        ++i;
      }
      continue;
    }
    atLineStart = false;
    if (c == '\'' || c == '"')
    {
      const char quote = c;
      ++i;
      const std::size_t start = i;
      while (i < n)
      {
        if (src[i] == '\r' || src[i] == '\n') break;
        if (src[i] == quote)
        {
          const bool nextIsWsOrEnd =
              (i + 1 >= n) || src[i + 1] == ' ' || src[i + 1] == '\t' || src[i + 1] == '\r' || src[i + 1] == '\n';
          if (nextIsWsOrEnd) break;
        }
        ++i;
      }
      tokens.push_back(CifToken{std::string(src.substr(start, i - start)), true});
      if (i < n && src[i] == quote) ++i;
      continue;
    }

    const std::size_t start = i;
    while (i < n && src[i] != ' ' && src[i] != '\t' && src[i] != '\r' && src[i] != '\n')
    {
      ++i;
    }
    tokens.push_back(CifToken{std::string(src.substr(start, i - start)), false});
  }
  return tokens;
}

ParsedCifDocument parseCifDocument(std::string_view cifContent, std::string_view sourceLabel)
{
  const std::vector<CifToken> tokens = tokenizeCif(cifContent);
  ParsedCifDocument doc{};
  bool sawDataBlock = false;

  auto isDirectiveOrTag = [](const CifToken& tok) -> bool
  {
    if (tok.wasQuoted || tok.text.empty()) return false;
    if (tok.text.front() == '_') return true;
    const std::string low = toLowerAscii(tok.text);
    return low == "loop_" || low.starts_with("data_") || low.starts_with("save_") || low == "stop_" || low == "global_";
  };

  auto hasAtomSiteLoop = [](const ParsedCifDocument& d) -> bool
  {
    for (const CifLoopTable& l : d.loops)
    {
      if (l.columnIndex("_atom_site_fract_x").has_value() || l.columnIndex("_atom_site_cartn_x").has_value() ||
          l.columnIndex("_atom_site_x").has_value())
      {
        return true;
      }
    }
    return false;
  };

  std::size_t pos = 0;
  while (pos < tokens.size())
  {
    const CifToken& tok = tokens[pos];
    if (!tok.wasQuoted)
    {
      const std::string low = toLowerAscii(tok.text);
      if (low.starts_with("data_"))
      {
        if (sawDataBlock && hasAtomSiteLoop(doc))
        {
          // Stop after the first crystal data block containing atomic sites (skipping metadata-only blocks like
          // data_global).
          break;
        }
        sawDataBlock = true;
        doc.blockName = tok.text.substr(5);
        doc.scalars.clear();
        doc.loops.clear();
        ++pos;
        continue;
      }
      if (low == "loop_")
      {
        ++pos;
        CifLoopTable table{};
        while (pos < tokens.size() && !tokens[pos].wasQuoted && !tokens[pos].text.empty() &&
               tokens[pos].text.front() == '_')
        {
          table.tags.push_back(toLowerAscii(tokens[pos].text));
          ++pos;
        }
        if (table.tags.empty())
        {
          throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: empty loop_ header in '{}'", sourceLabel));
        }
        std::vector<std::string> flatValues;
        while (pos < tokens.size() && !isDirectiveOrTag(tokens[pos]))
        {
          flatValues.push_back(tokens[pos].text);
          ++pos;
        }
        if (flatValues.size() % table.tags.size() != 0uz)
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd][CIF]: loop_ value count ({}) is not a multiple of tag count ({}) in '{}'",
                          flatValues.size(), table.tags.size(), sourceLabel));
        }
        const std::size_t nCols = table.tags.size();
        const std::size_t nRows = flatValues.size() / nCols;
        table.rows.reserve(nRows);
        for (std::size_t r = 0; r < nRows; ++r)
        {
          std::vector<std::string> row;
          row.reserve(nCols);
          for (std::size_t c = 0; c < nCols; ++c)
          {
            row.push_back(std::move(flatValues[r * nCols + c]));
          }
          table.rows.push_back(std::move(row));
        }
        doc.loops.push_back(std::move(table));
        continue;
      }
      if (!tok.text.empty() && tok.text.front() == '_')
      {
        const std::string key = toLowerAscii(tok.text);
        ++pos;
        if (pos >= tokens.size())
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd][CIF]: missing value for tag '{}' in '{}'", key, sourceLabel));
        }
        doc.scalars[key] = tokens[pos].text;
        ++pos;
        continue;
      }
      if (!sawDataBlock && pos == 0uz && doc.blockName.empty())
      {
        doc.blockName = tok.text;
      }
    }
    ++pos;
  }
  return doc;
}

FLCell cellFromCifParameters(double a, double b, double c, double alphaDeg, double betaDeg, double gammaDeg,
                             std::string_view sourceLabel)
{
  if (!(a > 0.0) || !(b > 0.0) || !(c > 0.0) || !(alphaDeg > 0.0 && alphaDeg < 180.0) ||
      !(betaDeg > 0.0 && betaDeg < 180.0) || !(gammaDeg > 0.0 && gammaDeg < 180.0))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: invalid unit-cell parameters in '{}'", sourceLabel));
  }
  const auto exactCosDeg = [](double deg) -> double
  { return (std::abs(deg - 90.0) < 1.0e-14) ? 0.0 : std::cos(deg * kDegToRad); };
  const double cosA = exactCosDeg(alphaDeg);
  const double cosB = exactCosDeg(betaDeg);
  const double cosG = exactCosDeg(gammaDeg);

  const double lx = a;
  const double xy = b * cosG;
  const double lySq = b * b - xy * xy;
  if (!(lySq > 1.0e-16))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: degenerate cell gamma angle in '{}'", sourceLabel));
  }
  const double ly = std::sqrt(lySq);
  const double xz = c * cosB;
  const double yz = (std::abs(cosA) == 0.0 && std::abs(xy) == 0.0) ? 0.0 : ((b * c * cosA - xy * xz) / ly);
  const double lzSq = c * c - xz * xz - yz * yz;
  if (!(lzSq > 1.0e-16))
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd][CIF]: degenerate triclinic cell volume in '{}'", sourceLabel));
  }
  const double lz = std::sqrt(lzSq);
  return FLCell(double3(0.0, 0.0, 0.0), lx, ly, lz, xy, xz, yz);
}

std::pair<std::string, std::size_t> resolveElementSymbolAndAtomicNumber(std::string_view rawToken,
                                                                        bool fromSiteLabelOnly,
                                                                        std::string_view sourceLabel)
{
  std::string s(rawToken);
  const std::size_t firstAlpha = s.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
  if (firstAlpha == std::string::npos)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd][CIF]: cannot extract chemical element from '{}' in '{}'", rawToken, sourceLabel));
  }
  s.erase(0, firstAlpha);

  const char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
  if (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[1])))
  {
    const char c1Orig = s[1];
    const char c1Low = static_cast<char>(std::tolower(static_cast<unsigned char>(c1Orig)));
    std::string twoLetter{c0, c1Low};
    if (twoLetter == "Lw") twoLetter = "Lr";

    const std::string oneCand(1, c0);
    const bool c0IsValidOneLetter =
        (PredefinedElements::atomicNumberData.find(oneCand) != PredefinedElements::atomicNumberData.end());
    const bool thirdIsAlpha = (s.size() >= 3 && std::isalpha(static_cast<unsigned char>(s[2])));
    const bool tryTwoFirst = !fromSiteLabelOnly || std::islower(static_cast<unsigned char>(c1Orig)) ||
                             (!c0IsValidOneLetter && !thirdIsAlpha);
    if (tryTwoFirst)
    {
      const auto it2 = PredefinedElements::atomicNumberData.find(twoLetter);
      if (it2 != PredefinedElements::atomicNumberData.end() && it2->second > 0)
      {
        return {PredefinedElements::predefinedElements[it2->second]._chemicalSymbol, it2->second};
      }
    }
  }

  const std::string oneLetter(1, c0);
  const auto it1 = PredefinedElements::atomicNumberData.find(oneLetter);
  if (it1 != PredefinedElements::atomicNumberData.end() && it1->second > 0)
  {
    return {PredefinedElements::predefinedElements[it1->second]._chemicalSymbol, it1->second};
  }

  if (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[1])))
  {
    std::string twoLetter{c0, static_cast<char>(std::tolower(static_cast<unsigned char>(s[1])))};
    if (twoLetter == "Lw") twoLetter = "Lr";
    const auto it2 = PredefinedElements::atomicNumberData.find(twoLetter);
    if (it2 != PredefinedElements::atomicNumberData.end() && it2->second > 0)
    {
      return {PredefinedElements::predefinedElements[it2->second]._chemicalSymbol, it2->second};
    }
  }

  throw std::invalid_argument(
      std::format("[FrenkelLadd][CIF]: unrecognized chemical element '{}' in '{}'", rawToken, sourceLabel));
}

bool isAlkaliAtomicNumber(std::size_t z) noexcept
{
  return z == 3 || z == 11 || z == 19 || z == 37 || z == 55 || z == 87;
}

bool isOrganicAtomicNumber(std::size_t z) noexcept { return z == 6 || z == 7 || z == 8 || z == 16; }

bool isNonMetalOrMetalloidAtomicNumber(std::size_t z) noexcept
{
  switch (z)
  {
    case 1:   // H
    case 2:   // He
    case 5:   // B
    case 6:   // C
    case 7:   // N
    case 8:   // O
    case 9:   // F
    case 10:  // Ne
    case 14:  // Si
    case 15:  // P
    case 16:  // S
    case 17:  // Cl
    case 18:  // Ar
    case 32:  // Ge
    case 33:  // As
    case 34:  // Se
    case 35:  // Br
    case 36:  // Kr
    case 51:  // Sb
    case 52:  // Te
    case 53:  // I
    case 54:  // Xe
    case 85:  // At
    case 86:  // Rn
      return true;
    default:
      return false;
  }
}

bool isMetalAtomicNumber(std::size_t z) noexcept { return z > 0 && !isNonMetalOrMetalloidAtomicNumber(z); }

std::string inferElementFromUffType(std::string_view uffType, const FLUff4MofAtomParams& params)
{
  if (!params.customElement.empty()) return params.customElement;
  if (uffType == "Du") return "H";
  const std::string prefix(uffType.substr(0, std::min<std::size_t>(2uz, uffType.size())));
  std::string cand;
  for (char ch : prefix)
  {
    if (std::isalpha(static_cast<unsigned char>(ch))) cand.push_back(ch);
  }
  if (cand == "Lw") cand = "Lr";
  const auto it = PredefinedElements::atomicNumberData.find(cand);
  if (it != PredefinedElements::atomicNumberData.end() && it->second > 0)
  {
    return PredefinedElements::predefinedElements[it->second]._chemicalSymbol;
  }
  if (!cand.empty())
  {
    const std::string one(1, cand[0]);
    const auto it1 = PredefinedElements::atomicNumberData.find(one);
    if (it1 != PredefinedElements::atomicNumberData.end() && it1->second > 0)
    {
      return PredefinedElements::predefinedElements[it1->second]._chemicalSymbol;
    }
  }
  throw std::invalid_argument(
      std::format("[FrenkelLadd][CIF]: cannot infer chemical element for force-field type '{}'", uffType));
}

bool isDivalentMIIUffType(std::string_view uffType)
{
  // Divalent trimer / paddlewheel M(II) sites used by R2-P MII_* keys:
  return uffType.starts_with("Co") || uffType.starts_with("Ni") || uffType.starts_with("Mg") ||
         uffType.starts_with("Zn") || uffType.starts_with("Cu") || uffType.starts_with("Cd") || uffType == "Fe4+2" ||
         uffType == "Fe6+2" || uffType == "Fe3+2" || uffType == "Mn4+2" || uffType == "Mn6+2" || uffType == "Mn3f2";
}

bool typeMatchesPattern(std::string_view actualType, std::string_view pattern,
                        const std::map<std::string, FLUff4MofAtomParams>& db)
{
  if (pattern == "*") return true;
  if (pattern == "@MII") return isDivalentMIIUffType(actualType);
  if (pattern == "@metal")
  {
    const auto it = db.find(std::string(actualType));
    if (it == db.end()) return false;
    const std::string el = inferElementFromUffType(actualType, it->second);
    const auto itZ = PredefinedElements::atomicNumberData.find(el);
    return itZ != PredefinedElements::atomicNumberData.end() && isMetalAtomicNumber(itZ->second);
  }
  if (!pattern.empty() && pattern.back() == '*')
  {
    return actualType.starts_with(pattern.substr(0, pattern.size() - 1));
  }
  return actualType == pattern;
}

struct RawAtomSite
{
  std::string cifLabel{};
  std::string element{};
  std::size_t atomicNumber{0};
  double3 fractPos{};
  double charge{0.0};
  std::string explicitFFType{};
};

struct GraphEdge
{
  std::size_t u{};
  std::size_t v{};
  int3 shiftVFromU{};  // r_uv = (s_v + shiftVFromU - s_u) * H
  double lengthA{0.0};
  double order{1.0};
  bool orderFromCif{false};
  bool aromaticRing{false};
  double r0UffA{0.0};
  double kUffKcalMolA2{0.0};
  FLBondCoeff finalCoeff{};
};

enum class Hybridization : std::uint8_t
{
  Sp3 = 0,
  Sp2 = 1,
  Sp = 2,
  Aromatic = 3
};

std::pair<double, int3> minimumImageDistanceAndShift(const FLCell& cell, const double3& sU, const double3& sV) noexcept
{
  const double3 ds = sV - sU;
  const int bx = -static_cast<int>(std::llround(ds.x));
  const int by = -static_cast<int>(std::llround(ds.y));
  const int bz = -static_cast<int>(std::llround(ds.z));

  double bestSq = std::numeric_limits<double>::max();
  int3 bestShift{};
  for (int ex = -1; ex <= 1; ++ex)
  {
    for (int ey = -1; ey <= 1; ++ey)
    {
      for (int ez = -1; ez <= 1; ++ez)
      {
        const int3 cand(bx + ex, by + ey, bz + ez);
        const double3 dr = cell.rowMultiply(
            ds + double3(static_cast<double>(cand.x), static_cast<double>(cand.y), static_cast<double>(cand.z)));
        const double dSq = dr.length_squared();
        if (dSq < bestSq)
        {
          bestSq = dSq;
          bestShift = cand;
        }
      }
    }
  }
  return {std::sqrt(bestSq), bestShift};
}

bool canPerceiveMetalMetalBond(std::size_t z1, std::size_t z2, bool allowAllMetalMetal) noexcept
{
  if (!isMetalAtomicNumber(z1) || !isMetalAtomicNumber(z2)) return true;
  if (allowAllMetalMetal) return true;
  // Disallow spurious covalent bonds across oxo/hydroxo/carboxylate-bridged s-block, p-block, early d^0 (Sc/Y/Ti/Zr/Hf/
  // Nb/Ta), lanthanide, and actinide clusters (e.g. Mg-MOF-74 rods, UiO-66 Zr6/Hf6 octahedra, MIL-125 Ti8 rings,
  // MIL-53 Al/Ga/In chains), while allowing paddlewheel & dimetal transition-metal bonds (Cu, Cr, Mo, W, Ru, Rh, etc.).
  auto isPaddlewheelOrDimetalCandidate = [](std::size_t z) noexcept -> bool
  {
    switch (z)
    {
      case 23:  // V
      case 24:  // Cr
      case 25:  // Mn
      case 26:  // Fe
      case 27:  // Co
      case 28:  // Ni
      case 29:  // Cu
      case 30:  // Zn
      case 42:  // Mo
      case 43:  // Tc
      case 44:  // Ru
      case 45:  // Rh
      case 46:  // Pd
      case 47:  // Ag
      case 48:  // Cd
      case 74:  // W
      case 75:  // Re
      case 76:  // Os
      case 77:  // Ir
      case 78:  // Pt
      case 79:  // Au
        return true;
      default:
        return false;
    }
  };
  return isPaddlewheelOrDimetalCandidate(z1) && isPaddlewheelOrDimetalCandidate(z2);
}

double covalentBondScaleFactor(std::size_t z1, std::size_t z2, double defaultScale) noexcept
{
  const std::size_t lo = std::min(z1, z2);
  const std::size_t hi = std::max(z1, z2);
  const bool z1Metal = isMetalAtomicNumber(z1);
  const bool z2Metal = isMetalAtomicNumber(z2);
  const bool hasMetal = z1Metal || z2Metal;

  if (z1Metal && z2Metal)
  {
    return std::max(defaultScale, 0.95);
  }

  double sf = defaultScale;
  if ((z1 == 9 || z2 == 9) && hasMetal) sf = 0.80;  // F - metal
  if ((z1 == 8 || z2 == 8) && hasMetal) sf = 0.82;  // O - metal (matches final assignment in lammps_interface)
  if ((z1 == 7 || z2 == 7) && hasMetal) sf = 0.82;  // N - metal (imidazolate / triazolate / pyrazine pillar bonds)
  if (lo == 1 && hi == 8) sf = 0.80;                // O - H
  if (lo == 6 && hi == 8) sf = 0.80;                // C - O
  if (lo == 1 && hi == 7) sf = 0.67;                // N - H
  if (lo == 7 && hi == 12) sf = 0.80;               // Mg - N
  if (lo == 1 && hi == 6) sf = 0.80;                // C - H
  return sf;
}

bool isCoplanarFourCoordinate(const FLCell& cell, const double3& sCenter,
                              std::span<const std::pair<double3, int3>> neighborFracAndShifts) noexcept
{
  if (neighborFracAndShifts.size() != 4uz) return false;
  std::array<double3, 4> vecs{};
  for (std::size_t k = 0; k < 4; ++k)
  {
    const int3 sh = neighborFracAndShifts[k].second;
    const double3 ds = (neighborFracAndShifts[k].first - sCenter) +
                       double3(static_cast<double>(sh.x), static_cast<double>(sh.y), static_cast<double>(sh.z));
    vecs[k] = cell.rowMultiply(ds);
  }
  double3 normal = double3::cross(vecs[0], vecs[1]);
  if (normal.length_squared() < 1.0e-8)
  {
    normal = double3::cross(vecs[0], vecs[2]);
  }
  const double nLen = normal.length();
  if (!(nLen > 1.0e-6)) return false;
  normal = normal / nLen;
  for (std::size_t k = 2; k < 4; ++k)
  {
    const double vLen = vecs[k].length();
    if (!(vLen > 1.0e-6)) return false;
    if (std::abs(double3::dot(vecs[k] / vLen, normal)) > 0.05) return false;
  }
  return true;
}

std::int64_t quantizeDouble(double val) noexcept
{
  if (std::abs(val) < 1.0e-15) return 0;
  return static_cast<std::int64_t>(std::llround(val * 1.0e11));
}
}  // namespace

FLCifBuildResult buildFrameworkFromCIFString(std::string_view cifContent, const FLCifBuildOptions& baseOptions,
                                             std::string_view sourceLabel)
{
  if (!caseInSensStringCompare(baseOptions.forceFieldName, "UFF4MOF") &&
      !caseInSensStringCompare(baseOptions.forceFieldName, "UFF4MOF-R2P") &&
      !caseInSensStringCompare(baseOptions.forceFieldName, "UFF"))
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: unsupported ForceField '{}' (expected 'UFF4MOF')",
                                            baseOptions.forceFieldName));
  }

  // Merge top-level options with JSON overrides if present.
  FLCifBuildOptions opts = baseOptions;
  const nlohmann::json& ov = opts.overrides;
  bool allowAllMetalMetalBonds = false;
  if (ov.is_object() && !ov.empty())
  {
    if (ov.contains("cutoff_A")) opts.cutoffA = ov.at("cutoff_A").get<double>();
    if (ov.contains("shift_potential")) opts.shiftPotential = ov.at("shift_potential").get<bool>();
    if (ov.contains("tail_correction")) opts.tailCorrection = ov.at("tail_correction").get<bool>();
    if (ov.contains("bond_scale_factor")) opts.defaultBondScaleFactor = ov.at("bond_scale_factor").get<double>();
    if (ov.contains("allow_all_metal_metal_bonds"))
    {
      allowAllMetalMetalBonds = ov.at("allow_all_metal_metal_bonds").get<bool>();
    }
    if (ov.contains("coulomb_style"))
    {
      const std::string cs = ov.at("coulomb_style").get<std::string>();
      if (caseInSensStringCompare(cs, "none") || caseInSensStringCompare(cs, "off"))
        opts.coulombStyle = FLCoulombStyle::None;
      else if (caseInSensStringCompare(cs, "cut") || caseInSensStringCompare(cs, "coul/cut"))
        opts.coulombStyle = FLCoulombStyle::Cut;
      else if (caseInSensStringCompare(cs, "dsf") || caseInSensStringCompare(cs, "coul/dsf"))
        opts.coulombStyle = FLCoulombStyle::Dsf;
      else if (caseInSensStringCompare(cs, "wolf") || caseInSensStringCompare(cs, "coul/wolf"))
        opts.coulombStyle = FLCoulombStyle::Wolf;
      else
        throw std::invalid_argument(
            std::format("[FrenkelLadd][CIF]: unknown coulomb_style '{}' (expected none, cut, dsf, or wolf)", cs));
    }
    if (ov.contains("coulomb_cutoff_A")) opts.coulombCutoffA = ov.at("coulomb_cutoff_A").get<double>();
    if (ov.contains("coulomb_alpha")) opts.coulombAlpha = ov.at("coulomb_alpha").get<double>();
    if (ov.contains("dielectric")) opts.dielectric = ov.at("dielectric").get<double>();
    auto readTriple = [&](std::string_view key, std::array<double, 3>& dst)
    {
      const auto& a = ov.at(std::string(key));
      if (!a.is_array() || a.size() != 3uz)
      {
        throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: '{}' must be a 3-element array", key));
      }
      dst = {a[0].get<double>(), a[1].get<double>(), a[2].get<double>()};
    };
    if (ov.contains("special_bonds"))
    {
      readTriple("special_bonds", opts.specialLJ);
      opts.specialCoulomb = opts.specialLJ;
    }
    if (ov.contains("special_lj")) readTriple("special_lj", opts.specialLJ);
    if (ov.contains("special_coul")) readTriple("special_coul", opts.specialCoulomb);
    if (ov.contains("lj_14_scale")) opts.specialLJ[2] = ov.at("lj_14_scale").get<double>();
    if (ov.contains("coul_14_scale")) opts.specialCoulomb[2] = ov.at("coul_14_scale").get<double>();
    if (ov.contains("mixing_rule"))
    {
      const std::string mixStr = ov.at("mixing_rule").get<std::string>();
      if (caseInSensStringCompare(mixStr, "geometric"))
      {
        opts.geometricMixing = true;
      }
      else if (caseInSensStringCompare(mixStr, "arithmetic") || caseInSensStringCompare(mixStr, "lorentz_berthelot") ||
               caseInSensStringCompare(mixStr, "lorentz-berthelot") || caseInSensStringCompare(mixStr, "lb"))
      {
        opts.geometricMixing = false;
      }
      else
      {
        throw std::invalid_argument(std::format(
            "[FrenkelLadd][CIF]: unknown mixing_rule '{}' (expected geometric or lorentz_berthelot)", mixStr));
      }
    }
  }
  if (!(opts.cutoffA > 0.0) || !(opts.dielectric > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd][CIF]: cutoff_A and dielectric must be positive");
  }
  if ((opts.coulombStyle == FLCoulombStyle::Dsf || opts.coulombStyle == FLCoulombStyle::Wolf) &&
      !(opts.coulombAlpha > 0.0))
  {
    throw std::invalid_argument("[FrenkelLadd][CIF]: coulomb_alpha must be positive for dsf/wolf");
  }
  for (std::size_t m = 0; m < 3; ++m)
  {
    if (!isFiniteValue(opts.specialLJ[m]) || opts.specialLJ[m] < 0.0 || opts.specialLJ[m] > 1.0 ||
        !isFiniteValue(opts.specialCoulomb[m]) || opts.specialCoulomb[m] < 0.0 || opts.specialCoulomb[m] > 1.0)
    {
      throw std::invalid_argument("[FrenkelLadd][CIF]: special_bonds weights must lie in [0, 1]");
    }
  }
  if (opts.tailCorrection)
  {
    throw std::invalid_argument("[FrenkelLadd][CIF]: tail_correction=true is disallowed for Frenkel-Ladd switching");
  }

  // Working copy of UFF4MOF database with optional user atom_types additions/modifications.
  std::map<std::string, FLUff4MofAtomParams> uffDb = builtinUff4MofDatabase();
  if (ov.is_object() && ov.contains("atom_types") && ov.at("atom_types").is_object())
  {
    const double twoPowOneSixth = std::pow(2.0, 1.0 / 6.0);
    for (const auto& [typeName, entry] : ov.at("atom_types").items())
    {
      if (!entry.is_object())
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd][CIF]: atom_types['{}'] must be a JSON object", typeName));
      }
      FLUff4MofAtomParams p{};
      const auto existingIt = uffDb.find(typeName);
      if (existingIt != uffDb.end())
      {
        p = existingIt->second;
      }
      else if (entry.contains("inherit"))
      {
        const std::string baseName = entry.at("inherit").get<std::string>();
        const auto baseIt = uffDb.find(baseName);
        if (baseIt == uffDb.end())
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd][CIF]: unknown inherit atom type '{}' for '{}'", baseName, typeName));
        }
        p = baseIt->second;
      }
      if (entry.contains("r1")) p.r1A = entry.at("r1").get<double>();
      if (entry.contains("theta0_deg")) p.theta0Deg = entry.at("theta0_deg").get<double>();
      if (entry.contains("theta0")) p.theta0Deg = entry.at("theta0").get<double>();
      if (entry.contains("x1")) p.x1A = entry.at("x1").get<double>();
      if (entry.contains("sigma")) p.x1A = entry.at("sigma").get<double>() * twoPowOneSixth;
      if (entry.contains("D1")) p.d1KcalMol = entry.at("D1").get<double>();
      if (entry.contains("epsilon")) p.d1KcalMol = entry.at("epsilon").get<double>();
      if (entry.contains("zeta")) p.zeta = entry.at("zeta").get<double>();
      if (entry.contains("Z1")) p.z1Eff = entry.at("Z1").get<double>();
      if (entry.contains("Vi")) p.viKcalMol = entry.at("Vi").get<double>();
      if (entry.contains("Uj")) p.ujKcalMol = entry.at("Uj").get<double>();
      if (entry.contains("Xi")) p.xiEn = entry.at("Xi").get<double>();
      if (entry.contains("hardness")) p.hardness = entry.at("hardness").get<double>();
      if (entry.contains("radius")) p.radiusA = entry.at("radius").get<double>();
      if (entry.contains("mass")) p.customMassU = entry.at("mass").get<double>();
      if (entry.contains("element")) p.customElement = entry.at("element").get<std::string>();
      uffDb[typeName] = p;
    }
  }

  // 1. Parse CIF cell, symmetry, atom sites, and optional _geom_bond_* loop.
  const ParsedCifDocument doc = parseCifDocument(cifContent, sourceLabel);
  auto requireScalarDouble = [&](std::string_view tag, double fallback, bool required) -> double
  {
    const auto it = doc.scalars.find(std::string(tag));
    if (it == doc.scalars.end())
    {
      if (required)
      {
        throw std::invalid_argument(
            std::format("[FrenkelLadd][CIF]: missing required cell tag '{}' in '{}'", tag, sourceLabel));
      }
      return fallback;
    }
    return parseCifDouble(it->second, tag);
  };

  const double cellA = requireScalarDouble("_cell_length_a", 0.0, true);
  const double cellB = requireScalarDouble("_cell_length_b", 0.0, true);
  const double cellC = requireScalarDouble("_cell_length_c", 0.0, true);
  const double cellAlpha = requireScalarDouble("_cell_angle_alpha", 90.0, false);
  const double cellBeta = requireScalarDouble("_cell_angle_beta", 90.0, false);
  const double cellGamma = requireScalarDouble("_cell_angle_gamma", 90.0, false);
  const FLCell cell = cellFromCifParameters(cellA, cellB, cellC, cellAlpha, cellBeta, cellGamma, sourceLabel);

  // Locate atom_site loop and optional geom_bond and symmetry_equiv_pos loops.
  const CifLoopTable* atomLoop = nullptr;
  const CifLoopTable* bondLoop = nullptr;
  std::vector<std::string> symOpStrings;
  for (const CifLoopTable& loop : doc.loops)
  {
    if (loop.columnIndex("_atom_site_fract_x").has_value() || loop.columnIndex("_atom_site_cartn_x").has_value() ||
        loop.columnIndex("_atom_site_x").has_value())
    {
      atomLoop = &loop;
    }
    if (loop.columnIndex("_geom_bond_atom_site_label_1").has_value() &&
        loop.columnIndex("_geom_bond_atom_site_label_2").has_value())
    {
      bondLoop = &loop;
    }
    if (const auto symCol = loop.columnIndex("_symmetry_equiv_pos_as_xyz"); symCol.has_value())
    {
      for (const auto& row : loop.rows) symOpStrings.push_back(row[*symCol]);
    }
    else if (const auto sgCol = loop.columnIndex("_space_group_symop_operation_xyz"); sgCol.has_value())
    {
      for (const auto& row : loop.rows) symOpStrings.push_back(row[*sgCol]);
    }
  }

  if (atomLoop == nullptr || atomLoop->rows.empty())
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd][CIF]: no _atom_site_* coordinates found in '{}'", sourceLabel));
  }

  const auto colLabel = atomLoop->columnIndex("_atom_site_label");
  const auto colTypeSym = atomLoop->columnIndex("_atom_site_type_symbol");
  const auto colDesc = atomLoop->columnIndex("_atom_site_description");
  const auto colOcc = atomLoop->columnIndex("_atom_site_occupancy");
  const auto colCharge = atomLoop->columnIndex("_atom_site_charge").has_value()
                             ? atomLoop->columnIndex("_atom_site_charge")
                             : atomLoop->columnIndex("_atom_site_partial_charge");
  const auto colFx = atomLoop->columnIndex("_atom_site_fract_x");
  const auto colFy = atomLoop->columnIndex("_atom_site_fract_y");
  const auto colFz = atomLoop->columnIndex("_atom_site_fract_z");
  const auto colCx = atomLoop->columnIndex("_atom_site_cartn_x").has_value()
                         ? atomLoop->columnIndex("_atom_site_cartn_x")
                         : atomLoop->columnIndex("_atom_site_x");
  const auto colCy = atomLoop->columnIndex("_atom_site_cartn_y").has_value()
                         ? atomLoop->columnIndex("_atom_site_cartn_y")
                         : atomLoop->columnIndex("_atom_site_y");
  const auto colCz = atomLoop->columnIndex("_atom_site_cartn_z").has_value()
                         ? atomLoop->columnIndex("_atom_site_cartn_z")
                         : atomLoop->columnIndex("_atom_site_z");

  const bool hasFrac = colFx.has_value() && colFy.has_value() && colFz.has_value();
  const bool hasCart = colCx.has_value() && colCy.has_value() && colCz.has_value();
  if (!hasFrac && !hasCart)
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd][CIF]: incomplete _atom_site coordinate columns in '{}'", sourceLabel));
  }
  if (!colTypeSym.has_value() && !colLabel.has_value())
  {
    throw std::invalid_argument(
        std::format("[FrenkelLadd][CIF]: need '_atom_site_type_symbol' or '_atom_site_label' in '{}'", sourceLabel));
  }

  std::vector<RawAtomSite> definedSites;
  definedSites.reserve(atomLoop->rows.size());
  for (std::size_t r = 0; r < atomLoop->rows.size(); ++r)
  {
    const auto& row = atomLoop->rows[r];
    if (colOcc.has_value() && row[*colOcc] != "." && row[*colOcc] != "?")
    {
      const double occ = parseCifDouble(row[*colOcc], "_atom_site_occupancy");
      if (occ < 1.0 - 1.0e-4)
      {
        throw std::invalid_argument(std::format(
            "[FrenkelLadd][CIF]: partial occupancy ({:.6g}) at row {} in '{}' (disordered CIF is unsupported)", occ,
            r + 1, sourceLabel));
      }
    }

    RawAtomSite site{};
    site.cifLabel = colLabel.has_value() ? row[*colLabel] : std::format("site_{}", r + 1);
    const std::string& rawElemToken = colTypeSym.has_value() ? row[*colTypeSym] : row[*colLabel];
    const auto [elemSym, zNum] =
        resolveElementSymbolAndAtomicNumber(rawElemToken, !colTypeSym.has_value(), sourceLabel);
    site.element = elemSym;
    site.atomicNumber = zNum;

    if (hasFrac)
    {
      site.fractPos = wrapUnitFractional(double3(parseCifDouble(row[*colFx], "_atom_site_fract_x"),
                                                 parseCifDouble(row[*colFy], "_atom_site_fract_y"),
                                                 parseCifDouble(row[*colFz], "_atom_site_fract_z")));
    }
    else
    {
      const double3 cart(parseCifDouble(row[*colCx], "_atom_site_Cartn_x"),
                         parseCifDouble(row[*colCy], "_atom_site_Cartn_y"),
                         parseCifDouble(row[*colCz], "_atom_site_Cartn_z"));
      site.fractPos = wrapUnitFractional(cell.toFractional(cart));
    }

    if (colCharge.has_value() && row[*colCharge] != "." && row[*colCharge] != "?")
    {
      site.charge = parseCifDouble(row[*colCharge], "_atom_site_charge");
    }
    if (colDesc.has_value() && row[*colDesc] != "." && row[*colDesc] != "?")
    {
      if (uffDb.contains(row[*colDesc]))
      {
        site.explicitFFType = row[*colDesc];
      }
    }
    definedSites.push_back(std::move(site));
  }

  // Resolve space group symmetry operations and expand asymmetric unit when needed.
  std::optional<std::size_t> hallNumber{};
  auto findScalar = [&](std::initializer_list<std::string_view> keys) -> std::optional<std::string>
  {
    for (std::string_view k : keys)
    {
      const auto it = doc.scalars.find(std::string(k));
      if (it != doc.scalars.end() && !it->second.empty() && it->second != "." && it->second != "?")
      {
        return it->second;
      }
    }
    return std::nullopt;
  };

  if (const auto hallStr = findScalar({"_symmetry_space_group_name_hall", "_space_group_name_hall"});
      hallStr.has_value())
  {
    hallNumber = SKSpaceGroup::HallNumber(*hallStr);
  }
  if (!hallNumber.has_value())
  {
    if (const auto hmStr =
            findScalar({"_symmetry_space_group_name_h-m", "_space_group_name_h-m_alt", "_space_group_name_h-m_full"});
        hmStr.has_value())
    {
      hallNumber = SKSpaceGroup::HallNumberFromHMString(*hmStr);
    }
  }
  if (!hallNumber.has_value())
  {
    if (const auto itStr = findScalar({"_symmetry_int_tables_number", "_space_group_it_number"}); itStr.has_value())
    {
      const auto itNum = static_cast<std::size_t>(std::llround(parseCifDouble(*itStr, "_space_group_IT_number")));
      hallNumber = SKSpaceGroup::HallNumberFromSpaceGroupNumber(itNum);
    }
  }

  std::vector<SKSeitzMatrix> parsedSeitzOps;
  for (const std::string& opExpr : symOpStrings)
  {
    const auto opOpt = SKSpaceGroup::parseCifSymmetryOperation(opExpr);
    if (!opOpt.has_value())
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd][CIF]: invalid symmetry operation '{}' in '{}'", opExpr, sourceLabel));
    }
    parsedSeitzOps.push_back(*opOpt);
  }

  const bool nonTrivialSymmetry =
      (parsedSeitzOps.size() > 1uz) || (parsedSeitzOps.empty() && hallNumber.value_or(1uz) > 1uz);
  std::vector<RawAtomSite> sites;
  bool symmetryExpanded = false;

  if (!nonTrivialSymmetry)
  {
    sites = std::move(definedSites);
  }
  else
  {
    symmetryExpanded = true;
    std::vector<RawAtomSite> expanded;
    if (!parsedSeitzOps.empty())
    {
      expanded.reserve(definedSites.size() * parsedSeitzOps.size());
      for (const RawAtomSite& base : definedSites)
      {
        for (const SKSeitzMatrix& op : parsedSeitzOps)
        {
          RawAtomSite img = base;
          img.fractPos = wrapUnitFractional((op.rotation * base.fractPos) + op.translation);
          expanded.push_back(std::move(img));
        }
      }
    }
    else
    {
      SKSpaceGroup sg(hallNumber.value_or(1uz));
      for (const RawAtomSite& base : definedSites)
      {
        const std::vector<double3> symPositions = sg.listOfSymmetricPositions(base.fractPos);
        for (const double3& pos : symPositions)
        {
          RawAtomSite img = base;
          img.fractPos = wrapUnitFractional(pos);
          expanded.push_back(std::move(img));
        }
      }
    }

    // Eliminate symmetry-image duplicates within 0.10 A minimum-image distance (preserving first appearance order).
    sites.reserve(expanded.size());
    for (std::size_t i = 0; i < expanded.size(); ++i)
    {
      bool duplicate = false;
      for (std::size_t j = 0; j < sites.size(); ++j)
      {
        const auto [distA, _] = minimumImageDistanceAndShift(cell, sites[j].fractPos, expanded[i].fractPos);
        if (distA < 0.10)
        {
          duplicate = true;
          break;
        }
      }
      if (!duplicate)
      {
        sites.push_back(std::move(expanded[i]));
      }
    }
  }

  const std::size_t nAtoms = sites.size();
  if (nAtoms == 0uz)
  {
    throw std::invalid_argument(std::format("[FrenkelLadd][CIF]: expanded unit cell has 0 atoms in '{}'", sourceLabel));
  }

  // 2. Build periodic covalent bond graph (either from _geom_bond_* loop or grid-accelerated covalent perception).
  std::vector<GraphEdge> edges;
  std::vector<std::vector<std::size_t>> adjEdges(nAtoms);
  std::map<std::pair<std::size_t, std::size_t>, std::size_t> pairToEdge;
  bool usedCifBondLoop = false;

  auto registerEdge = [&](std::size_t a, std::size_t b, double orderVal, bool fromCif)
  {
    if (a == b) return;
    const std::size_t u = std::min(a, b);
    const std::size_t v = std::max(a, b);
    const auto key = std::make_pair(u, v);
    if (pairToEdge.contains(key)) return;
    const auto [distA, shiftVFromU] = minimumImageDistanceAndShift(cell, sites[u].fractPos, sites[v].fractPos);
    if (!(distA > 0.10))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd][CIF]: overlapping atoms ({} and {}) at distance {:.6g} A in '{}'", u + 1, v + 1,
                      distA, sourceLabel));
    }
    if (!(distA < 3.5))
    {
      throw std::invalid_argument(std::format(
          "[FrenkelLadd][CIF]: bond ({}, {}) minimum-image distance {:.6g} A exceeds 3.5 A covalent bound in '{}'",
          u + 1, v + 1, distA, sourceLabel));
    }
    const std::size_t eIdx = edges.size();
    edges.push_back(GraphEdge{u, v, shiftVFromU, distA, orderVal, fromCif, false, 0.0, 0.0, FLBondCoeff{}});
    pairToEdge[key] = eIdx;
    adjEdges[u].push_back(eIdx);
    adjEdges[v].push_back(eIdx);
  };

  if (bondLoop != nullptr && !bondLoop->rows.empty() && !symmetryExpanded)
  {
    std::map<std::string, std::size_t> labelToIndex;
    bool uniqueLabels = true;
    for (std::size_t i = 0; i < nAtoms; ++i)
    {
      if (!labelToIndex.emplace(sites[i].cifLabel, i).second)
      {
        uniqueLabels = false;
        break;
      }
    }
    if (uniqueLabels)
    {
      const auto colL1 = *bondLoop->columnIndex("_geom_bond_atom_site_label_1");
      const auto colL2 = *bondLoop->columnIndex("_geom_bond_atom_site_label_2");
      const auto colBondType = bondLoop->columnIndex("_ccdc_geom_bond_type");
      usedCifBondLoop = true;
      for (const auto& row : bondLoop->rows)
      {
        const auto it1 = labelToIndex.find(row[colL1]);
        const auto it2 = labelToIndex.find(row[colL2]);
        if (it1 == labelToIndex.end() || it2 == labelToIndex.end())
        {
          throw std::invalid_argument(
              std::format("[FrenkelLadd][CIF]: _geom_bond references unknown atom label ('{}' or '{}') in '{}'",
                          row[colL1], row[colL2], sourceLabel));
        }
        double bo = 1.0;
        bool hasCcdcOrder = false;
        if (colBondType.has_value())
        {
          const std::string& bt = row[*colBondType];
          if (bt == "S" || bt == "s")
          {
            bo = 1.0;
            hasCcdcOrder = true;
          }
          else if (bt == "D" || bt == "d")
          {
            bo = 2.0;
            hasCcdcOrder = true;
          }
          else if (bt == "T" || bt == "t")
          {
            bo = 3.0;
            hasCcdcOrder = true;
          }
          else if (bt == "A" || bt == "a")
          {
            bo = 1.5;
            hasCcdcOrder = true;
          }
        }
        registerEdge(it1->second, it2->second, bo, hasCcdcOrder);
      }
    }
  }

  if (!usedCifBondLoop)
  {
    // Spatial fractional binning for fast O(N) covalent bond perception.
    constexpr double kMaxBondSearchA = 3.45;
    const double3 widths = cell.perpendicularHeights();
    const int nx = std::max(1, static_cast<int>(std::floor(widths.x / kMaxBondSearchA)));
    const int ny = std::max(1, static_cast<int>(std::floor(widths.y / kMaxBondSearchA)));
    const int nz = std::max(1, static_cast<int>(std::floor(widths.z / kMaxBondSearchA)));

    if (nx >= 3 && ny >= 3 && nz >= 3)
    {
      const auto nyU = static_cast<std::size_t>(ny);
      const auto nzU = static_cast<std::size_t>(nz);
      std::vector<std::vector<std::size_t>> bins(static_cast<std::size_t>(nx) * nyU * nzU);
      for (std::size_t i = 0; i < nAtoms; ++i)
      {
        const int bx = std::clamp(static_cast<int>(sites[i].fractPos.x * static_cast<double>(nx)), 0, nx - 1);
        const int by = std::clamp(static_cast<int>(sites[i].fractPos.y * static_cast<double>(ny)), 0, ny - 1);
        const int bz = std::clamp(static_cast<int>(sites[i].fractPos.z * static_cast<double>(nz)), 0, nz - 1);
        bins[(static_cast<std::size_t>(bx) * nyU + static_cast<std::size_t>(by)) * nzU + static_cast<std::size_t>(bz)]
            .push_back(i);
      }

      for (int bx = 0; bx < nx; ++bx)
      {
        for (int by = 0; by < ny; ++by)
        {
          for (int bz = 0; bz < nz; ++bz)
          {
            const std::size_t homeIdx = (static_cast<std::size_t>(bx) * nyU + static_cast<std::size_t>(by)) * nzU +
                                        static_cast<std::size_t>(bz);
            const auto& homeAtoms = bins[homeIdx];
            if (homeAtoms.empty()) continue;

            for (int dx = -1; dx <= 1; ++dx)
            {
              const int nbx = (bx + dx + nx) % nx;
              for (int dy = -1; dy <= 1; ++dy)
              {
                const int nby = (by + dy + ny) % ny;
                for (int dz = -1; dz <= 1; ++dz)
                {
                  const int nbz = (bz + dz + nz) % nz;
                  const std::size_t nbIdx =
                      (static_cast<std::size_t>(nbx) * nyU + static_cast<std::size_t>(nby)) * nzU +
                      static_cast<std::size_t>(nbz);
                  const auto& nbAtoms = bins[nbIdx];
                  if (nbAtoms.empty()) continue;

                  for (std::size_t i : homeAtoms)
                  {
                    const std::size_t z1 = sites[i].atomicNumber;
                    const double rCov1 = PredefinedElements::predefinedElements[z1]._covalentRadius;
                    for (std::size_t j : nbAtoms)
                    {
                      if (j <= i) continue;
                      const std::size_t z2 = sites[j].atomicNumber;
                      const auto [distA, _] = minimumImageDistanceAndShift(cell, sites[i].fractPos, sites[j].fractPos);
                      if (distA < 0.10)
                      {
                        throw std::invalid_argument(
                            std::format("[FrenkelLadd][CIF]: overlapping atoms ({} and {}) at {:.6g} A in '{}'", i + 1,
                                        j + 1, distA, sourceLabel));
                      }
                      if (isAlkaliAtomicNumber(z1) || isAlkaliAtomicNumber(z2)) continue;
                      if (!canPerceiveMetalMetalBond(z1, z2, allowAllMetalMetalBonds)) continue;
                      if (isMetalAtomicNumber(z1) && isMetalAtomicNumber(z2) && distA >= 3.05) continue;
                      const double rCovSum = rCov1 + PredefinedElements::predefinedElements[z2]._covalentRadius;
                      const double sf = covalentBondScaleFactor(z1, z2, opts.defaultBondScaleFactor);
                      if (distA * sf < rCovSum)
                      {
                        registerEdge(i, j, 1.0, false);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    else
    {
      for (std::size_t i = 0; i < nAtoms; ++i)
      {
        const std::size_t z1 = sites[i].atomicNumber;
        const double rCov1 = PredefinedElements::predefinedElements[z1]._covalentRadius;
        for (std::size_t j = i + 1; j < nAtoms; ++j)
        {
          const std::size_t z2 = sites[j].atomicNumber;
          const auto [distA, _] = minimumImageDistanceAndShift(cell, sites[i].fractPos, sites[j].fractPos);
          if (distA < 0.10)
          {
            throw std::invalid_argument(
                std::format("[FrenkelLadd][CIF]: overlapping atoms ({} and {}) at {:.6g} A in '{}'", i + 1, j + 1,
                            distA, sourceLabel));
          }
          if (isAlkaliAtomicNumber(z1) || isAlkaliAtomicNumber(z2)) continue;
          if (!canPerceiveMetalMetalBond(z1, z2, allowAllMetalMetalBonds)) continue;
          if (isMetalAtomicNumber(z1) && isMetalAtomicNumber(z2) && distA >= 3.05) continue;
          const double rCovSum = rCov1 + PredefinedElements::predefinedElements[z2]._covalentRadius;
          const double sf = covalentBondScaleFactor(z1, z2, opts.defaultBondScaleFactor);
          if (distA * sf < rCovSum)
          {
            registerEdge(i, j, 1.0, false);
          }
        }
      }
    }
  }

  std::ranges::sort(edges,
                    [](const GraphEdge& a, const GraphEdge& b) { return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v); });
  adjEdges.assign(nAtoms, {});
  pairToEdge.clear();
  for (std::size_t eIdx = 0; eIdx < edges.size(); ++eIdx)
  {
    adjEdges[edges[eIdx].u].push_back(eIdx);
    adjEdges[edges[eIdx].v].push_back(eIdx);
    pairToEdge[{edges[eIdx].u, edges[eIdx].v}] = eIdx;
  }

  auto otherEndpoint = [&](std::size_t eIdx, std::size_t node) -> std::size_t
  { return (edges[eIdx].u == node) ? edges[eIdx].v : edges[eIdx].u; };

  auto shiftNeighborFromNode = [&](std::size_t eIdx, std::size_t node) -> int3
  { return (edges[eIdx].u == node) ? edges[eIdx].shiftVFromU : -edges[eIdx].shiftVFromU; };

  // Connected-component subnetwork tags (molecule IDs 1..M, distinguishing interpenetrated nets).
  std::vector<std::size_t> moleculeByAtom(nAtoms, 0uz);
  std::size_t numSubnetworks = 0uz;
  for (std::size_t start = 0; start < nAtoms; ++start)
  {
    if (moleculeByAtom[start] != 0uz) continue;
    ++numSubnetworks;
    std::vector<std::size_t> stack{start};
    moleculeByAtom[start] = numSubnetworks;
    while (!stack.empty())
    {
      const std::size_t cur = stack.back();
      stack.pop_back();
      for (std::size_t eIdx : adjEdges[cur])
      {
        const std::size_t nb = otherEndpoint(eIdx, cur);
        if (moleculeByAtom[nb] == 0uz)
        {
          moleculeByAtom[nb] = numSubnetworks;
          stack.push_back(nb);
        }
      }
    }
  }

  // Detect R2-P fit block (either top-level dry_fit.json keys or nested under "r2p_fit").
  const nlohmann::json* r2pFit = nullptr;
  if (ov.is_object())
  {
    if (ov.contains("r2p_fit") && ov.at("r2p_fit").is_object())
    {
      r2pFit = &ov.at("r2p_fit");
    }
    else if (ov.contains("Ti_mu3") || ov.contains("Ti_carboxylate") || ov.contains("MII_mu3") ||
             ov.contains("MII_carboxylate") || ov.contains("CO") || ov.contains("O_C_O"))
    {
      r2pFit = &ov;
    }
  }

  // The hMOF library uses lammps-interface UFF4MOF terms with the node and
  // linker bond orders of its building blocks. The same typing can be requested
  // without fitting any terms, e.g. for Cr3F controls.
  const bool nodeFit = r2pFit != nullptr && r2pFit->contains("Ti_mu3") && r2pFit->contains("MII_mu3");
  const bool hmof = ov.is_object() && ov.value("hmof_typing", nodeFit);

  // 3. Perceive <= 10-membered aromatic organic cycles, hybridizations, and bond orders.
  std::vector<bool> inAromaticCycle(nAtoms, false);
  for (std::size_t eIdx = 0; eIdx < edges.size(); ++eIdx)
  {
    const std::size_t u = edges[eIdx].u;
    const std::size_t v = edges[eIdx].v;
    if (!isOrganicAtomicNumber(sites[u].atomicNumber) || !isOrganicAtomicNumber(sites[v].atomicNumber))
    {
      continue;
    }
    if (adjEdges[u].size() > 3uz || adjEdges[v].size() > 3uz)
    {
      continue;
    }

    // Bounded BFS up to path length 9 edges (cycle size <= 10 atoms) on organic degree <= 3 subgraph.
    std::map<std::size_t, std::size_t> dist;
    std::map<std::size_t, std::vector<std::size_t>> parents;
    std::deque<std::size_t> queue;
    dist[u] = 0uz;
    queue.push_back(u);
    std::optional<std::size_t> bestDist{};

    while (!queue.empty())
    {
      const std::size_t cur = queue.front();
      queue.pop_front();
      const std::size_t d = dist[cur];
      if (bestDist.has_value() && d >= *bestDist) continue;
      if (d >= 9uz) continue;

      for (std::size_t nbEdge : adjEdges[cur])
      {
        if (nbEdge == eIdx) continue;
        const std::size_t nb = otherEndpoint(nbEdge, cur);
        if (!isOrganicAtomicNumber(sites[nb].atomicNumber) || adjEdges[nb].size() > 3uz) continue;
        const auto itD = dist.find(nb);
        if (itD == dist.end())
        {
          dist[nb] = d + 1uz;
          parents[nb].push_back(cur);
          if (nb == v) bestDist = d + 1uz;
          queue.push_back(nb);
        }
        else if (itD->second == d + 1uz)
        {
          parents[nb].push_back(cur);
        }
      }
    }

    if (bestDist.has_value() && (*bestDist + 1uz) <= 10uz)
    {
      edges[eIdx].aromaticRing = true;
      std::vector<std::size_t> backStack{v};
      std::set<std::size_t> visitedBack{v};
      while (!backStack.empty())
      {
        const std::size_t node = backStack.back();
        backStack.pop_back();
        inAromaticCycle[node] = true;
        const auto itP = parents.find(node);
        if (itP != parents.end())
        {
          for (std::size_t par : itP->second)
          {
            if (visitedBack.insert(par).second)
            {
              backStack.push_back(par);
            }
          }
        }
      }
    }
  }

  // A bounded ring search misses the meso bridges of a porphyrin. Each
  // sp2 bridge connects two pyrrole alpha carbons through conjugated bonds.
  std::vector<bool> porphyrinN(nAtoms, false);
  if (hmof)
  {
    auto pyrroleN = [&](std::size_t alpha)
    {
      if (sites[alpha].atomicNumber == 6 && inAromaticCycle[alpha] && adjEdges[alpha].size() == 3uz)
      {
        for (std::size_t e : adjEdges[alpha])
        {
          const std::size_t n = otherEndpoint(e, alpha);
          if (edges[e].aromaticRing && sites[n].atomicNumber == 7) return n;
        }
      }
      return nAtoms;
    };
    for (std::size_t i = 0; i < nAtoms; ++i)
    {
      if (inAromaticCycle[i] || sites[i].atomicNumber != 6 || adjEdges[i].size() != 3uz) continue;
      std::array<std::size_t, 3> links{}, nitrogens{};
      std::size_t count = 0;
      for (std::size_t e : adjEdges[i])
      {
        const std::size_t n = pyrroleN(otherEndpoint(e, i));
        if (n == nAtoms) continue;
        links[count] = e;
        nitrogens[count++] = n;
      }
      if (count != 2uz || nitrogens[0] == nitrogens[1]) continue;
      inAromaticCycle[i] = true;
      for (std::size_t j = 0; j < count; ++j)
      {
        edges[links[j]].aromaticRing = true;
        porphyrinN[nitrogens[j]] = true;
      }
    }
  }

  std::vector<Hybridization> hyb(nAtoms, Hybridization::Sp3);
  for (std::size_t i = 0; i < nAtoms; ++i)
  {
    const std::size_t z = sites[i].atomicNumber;
    const std::size_t deg = adjEdges[i].size();
    if (z == 6)
    {
      hyb[i] = (deg >= 4uz) ? Hybridization::Sp3 : (deg == 3uz ? Hybridization::Sp2 : Hybridization::Sp);
    }
    else if (z == 7)
    {
      hyb[i] = (deg >= 3uz) ? Hybridization::Sp3
                            : (deg == 2uz ? Hybridization::Sp2 : (deg == 1uz ? Hybridization::Sp : Hybridization::Sp3));
    }
    else if (z == 8)
    {
      if (deg >= 2uz)
      {
        bool allMetalNeighbors = true;
        for (std::size_t eIdx : adjEdges[i])
        {
          if (!isMetalAtomicNumber(sites[otherEndpoint(eIdx, i)].atomicNumber))
          {
            allMetalNeighbors = false;
            break;
          }
        }
        hyb[i] = allMetalNeighbors ? Hybridization::Sp2 : Hybridization::Sp3;
      }
      else if (deg == 1uz)
      {
        hyb[i] = Hybridization::Sp2;
      }
    }
    else if (z == 16)
    {
      hyb[i] = (deg >= 2uz) ? Hybridization::Sp3 : (deg == 1uz ? Hybridization::Sp2 : Hybridization::Sp3);
    }
    if (inAromaticCycle[i])
    {
      hyb[i] = Hybridization::Aromatic;
    }
  }

  auto isOrganicOrH = [](std::size_t z) noexcept { return isOrganicAtomicNumber(z) || z == 1; };

  for (std::size_t eIdx = 0; eIdx < edges.size(); ++eIdx)
  {
    GraphEdge& edge = edges[eIdx];
    const std::size_t u = edge.u;
    const std::size_t v = edge.v;
    const std::size_t zU = sites[u].atomicNumber;
    const std::size_t zV = sites[v].atomicNumber;

    if (edge.aromaticRing && !edge.orderFromCif)
    {
      edge.order = 1.5;
    }

    if ((zU == 6 && zV == 8) || (zU == 8 && zV == 6))
    {
      const std::size_t car = (zU == 6) ? u : v;
      const std::size_t oxy = (zU == 6) ? v : u;
      std::vector<std::size_t> carOtherO;
      bool carHasN = false;
      for (std::size_t ce : adjEdges[car])
      {
        const std::size_t nb = otherEndpoint(ce, car);
        if (nb == oxy) continue;
        if (sites[nb].atomicNumber == 8) carOtherO.push_back(nb);
        if (sites[nb].atomicNumber == 7) carHasN = true;
      }
      std::vector<std::size_t> oxyOther;
      bool oxyAllOrg = true;
      for (std::size_t oe : adjEdges[oxy])
      {
        const std::size_t nb = otherEndpoint(oe, oxy);
        if (nb == car) continue;
        oxyOther.push_back(nb);
        if (!isOrganicOrH(sites[nb].atomicNumber)) oxyAllOrg = false;
      }

      if (!carOtherO.empty())
      {
        const std::size_t at = carOtherO.front();
        if (adjEdges[at].size() == 1uz)
        {
          if (adjEdges[oxy].size() == 1uz)
          {
            hyb[car] = Hybridization::Sp;
            hyb[oxy] = Hybridization::Sp2;
            if (!edge.orderFromCif) edge.order = 2.0;
          }
          else if (oxyAllOrg)
          {
            hyb[car] = Hybridization::Sp2;
            hyb[oxy] = Hybridization::Sp2;
            if (!edge.orderFromCif) edge.order = 1.0;
          }
          else
          {
            hyb[car] = Hybridization::Aromatic;
            hyb[oxy] = Hybridization::Aromatic;
            if (!edge.orderFromCif) edge.order = 1.5;
          }
        }
        else
        {
          bool atAllOrg = true;
          for (std::size_t ae : adjEdges[at])
          {
            if (!isOrganicOrH(sites[otherEndpoint(ae, at)].atomicNumber)) atAllOrg = false;
          }
          if (atAllOrg)
          {
            if (oxyOther.empty())
            {
              hyb[car] = Hybridization::Sp2;
              hyb[oxy] = Hybridization::Sp2;
              if (!edge.orderFromCif) edge.order = 2.0;
            }
            else
            {
              hyb[car] = Hybridization::Aromatic;
              hyb[oxy] = Hybridization::Aromatic;
              if (!edge.orderFromCif) edge.order = 1.5;
            }
          }
          else
          {
            hyb[car] = Hybridization::Aromatic;
            hyb[oxy] = Hybridization::Aromatic;
            if (!edge.orderFromCif) edge.order = 1.5;
          }
        }
      }
      else if (carHasN)
      {
        if (adjEdges[oxy].size() == 1uz)
        {
          hyb[car] = Hybridization::Aromatic;
          hyb[oxy] = Hybridization::Aromatic;
          if (!edge.orderFromCif) edge.order = 1.5;
        }
      }
      else
      {
        if (!oxyOther.empty())
        {
          if (!inAromaticCycle[oxy]) hyb[oxy] = Hybridization::Sp3;
          if (!edge.orderFromCif && !edge.aromaticRing) edge.order = 1.0;
        }
        else if (inAromaticCycle[car] && hyb[car] == Hybridization::Aromatic)
        {
          hyb[oxy] = Hybridization::Aromatic;
          if (!edge.orderFromCif) edge.order = 1.5;
        }
        else
        {
          hyb[oxy] = Hybridization::Sp2;
          if (!edge.orderFromCif) edge.order = 2.0;
        }
      }
    }
    else if (((zU == 6 && zV == 7) || (zU == 7 && zV == 6)) && !edge.aromaticRing)
    {
      const std::size_t car = (zU == 6) ? u : v;
      const std::size_t nit = (zU == 6) ? v : u;
      bool carHasO = false;
      for (std::size_t ce : adjEdges[car])
      {
        const std::size_t nb = otherEndpoint(ce, car);
        if (nb != nit && sites[nb].atomicNumber == 8) carHasO = true;
      }
      std::vector<std::size_t> nitOther;
      bool nitOnlyH = true;
      bool nitOnlyO = true;
      for (std::size_t ne : adjEdges[nit])
      {
        const std::size_t nb = otherEndpoint(ne, nit);
        if (nb == car) continue;
        nitOther.push_back(nb);
        if (sites[nb].atomicNumber != 1) nitOnlyH = false;
        if (sites[nb].atomicNumber != 8) nitOnlyO = false;
      }
      if (hyb[car] == Hybridization::Aromatic && !nitOther.empty() && nitOnlyH)
      {
        hyb[nit] = Hybridization::Aromatic;
        if (!edge.orderFromCif) edge.order = 1.5;
      }
      else if (adjEdges[car].size() == 3uz && nitOther.size() >= 2uz)
      {
        if (carHasO)
        {
          hyb[nit] = Hybridization::Aromatic;
          if (!edge.orderFromCif) edge.order = 1.5;
        }
        if (nitOnlyO)
        {
          hyb[nit] = Hybridization::Aromatic;
          if (!edge.orderFromCif) edge.order = 1.0;
          for (std::size_t oAtom : nitOther)
          {
            hyb[oAtom] = Hybridization::Aromatic;
            const auto itNO = pairToEdge.find({std::min(nit, oAtom), std::max(nit, oAtom)});
            if (itNO != pairToEdge.end() && !edges[itNO->second].orderFromCif)
            {
              edges[itNO->second].order = 1.5;
            }
          }
        }
      }
    }
    else if (!inAromaticCycle[u] && !inAromaticCycle[v] && isOrganicAtomicNumber(zU) && isOrganicAtomicNumber(zV) &&
             !edge.orderFromCif)
    {
      if (hyb[u] == Hybridization::Sp2 && hyb[v] == Hybridization::Sp2)
      {
        edge.order = 2.0;
      }
      else if (hyb[u] == Hybridization::Sp && hyb[v] == Hybridization::Sp)
      {
        edge.order = 3.0;
      }
    }
  }

  // The hMOF CIFs may encode delocalized rings as alternating single
  // and double bonds. Recover the building-block orders before generating
  // any terms. Preserve explicit atom types and subsequent user overrides.
  if (hmof)
  {
    for (auto& edge : edges)
    {
      if (edge.aromaticRing) edge.order = 1.5;
      const bool carbonFirst = sites[edge.u].atomicNumber == 6;
      const std::size_t c = carbonFirst ? edge.u : edge.v;
      const std::size_t o = carbonFirst ? edge.v : edge.u;
      if (sites[c].atomicNumber != 6 || sites[o].atomicNumber != 8 || adjEdges[c].size() != 3uz) continue;
      if (adjEdges[o].size() == 1uz)
      {
        // Keep the amide C-N resonance, but use a localized C=O bond.
        for (std::size_t e : adjEdges[c])
        {
          const std::size_t n = otherEndpoint(e, c);
          if (sites[n].atomicNumber != 7) continue;
          hyb[c] = hyb[o] = Hybridization::Sp2;
          hyb[n] = Hybridization::Aromatic;
          edge.order = 2.0;
          edges[e].order = 1.5;
        }
      }
      else if (adjEdges[o].size() == 2uz &&
               std::ranges::any_of(adjEdges[o], [&](std::size_t e)
                                   { return isMetalAtomicNumber(sites[otherEndpoint(e, o)].atomicNumber); }))
      {
        edge.order = 1.5;
      }
    }
  }

  // 4. Assign UFF4MOF atom types (non-metals first so metal SBU rules can inspect neighboring O_2_z / O_3_f types).
  std::vector<std::string> siteTypes(nAtoms);
  for (std::size_t i = 0; i < nAtoms; ++i)
  {
    if (!sites[i].explicitFFType.empty())
    {
      siteTypes[i] = sites[i].explicitFFType;
      continue;
    }

    const std::size_t z = sites[i].atomicNumber;
    const std::string& el = sites[i].element;
    const std::size_t deg = adjEdges[i].size();

    if (isMetalAtomicNumber(z)) continue;

    if (z == 1)
    {
      siteTypes[i] = "H_";
    }
    else if (z == 9 || z == 17 || z == 35 || z == 53 || z == 85)
    {
      siteTypes[i] = (z == 9) ? "F_" : (z == 53 ? "I_" : el);
    }
    else if (z == 8)
    {
      bool allMetals = (deg > 0uz);
      bool allMetalsOrH = (deg > 0uz);
      bool allMetalsOrC = (deg > 0uz);
      bool anyMetal = false;
      bool allSiOrAl = (deg > 0uz);
      bool allZrOrHf = (deg > 0uz);
      for (std::size_t eIdx : adjEdges[i])
      {
        const std::size_t nbZ = sites[otherEndpoint(eIdx, i)].atomicNumber;
        const bool nbMetal = isMetalAtomicNumber(nbZ);
        if (!nbMetal) allMetals = false;
        if (nbMetal) anyMetal = true;
        if (!nbMetal && nbZ != 1) allMetalsOrH = false;
        if (!nbMetal && nbZ != 6) allMetalsOrC = false;
        if (nbZ != 14 && nbZ != 13) allSiOrAl = false;
        if (nbZ != 40 && nbZ != 72) allZrOrHf = false;
      }

      if (deg == 4uz && allMetalsOrH)
      {
        siteTypes[i] = "O_3_f";
      }
      else if (deg == 3uz)
      {
        if (allMetals)
        {
          siteTypes[i] = allZrOrHf ? "O_3_f" : "O_2_z";
        }
        else if (allMetalsOrH)
        {
          // Bridging mu2-OH (2 metals + 1 H, e.g. MIL-53) -> sp3 framework O_3_f; coordinated water (1 metal + 2 H) ->
          // O_3. Neither is trigonal planar sp2 O_2, avoiding an unphysical planar improper out-of-plane term.
          std::size_t nMetalNb = 0uz;
          for (std::size_t eIdx : adjEdges[i])
          {
            if (isMetalAtomicNumber(sites[otherEndpoint(eIdx, i)].atomicNumber)) ++nMetalNb;
          }
          siteTypes[i] = (nMetalNb >= 2uz) ? "O_3_f" : "O_3";
        }
        else
        {
          siteTypes[i] = "O_2";
        }
      }
      else if (deg == 2uz)
      {
        if (allSiOrAl)
        {
          siteTypes[i] = "O_3_z";
        }
        else if (allMetalsOrC && (anyMetal || !hmof))
        {
          siteTypes[i] = "O_2";
        }
        else
        {
          siteTypes[i] = (hyb[i] == Hybridization::Aromatic) ? "O_R" : (hyb[i] == Hybridization::Sp2 ? "O_2" : "O_3");
        }
      }
      else if (deg == 1uz)
      {
        siteTypes[i] = "O_2";
      }
      else
      {
        siteTypes[i] = "O_3";
      }
    }
    else if (z == 6 || z == 7)
    {
      const char suffix = (hyb[i] == Hybridization::Aromatic)
                              ? 'R'
                              : (hyb[i] == Hybridization::Sp2 ? '2' : (hyb[i] == Hybridization::Sp ? '1' : '3'));
      siteTypes[i] = std::format("{}_{}", el, suffix);
    }
    else if (z == 16)
    {
      if (hyb[i] == Hybridization::Aromatic)
        siteTypes[i] = "S_R";
      else if (hyb[i] == Hybridization::Sp2)
        siteTypes[i] = "S_2";
      else if (deg >= 4uz)
        siteTypes[i] = "S_3+6";
      else if (deg == 3uz)
        siteTypes[i] = "S_3+4";
      else
        siteTypes[i] = "S_3+2";
    }
    else if (z == 5)
    {
      siteTypes[i] = (deg <= 3uz) ? "B_2" : "B_3";
    }
    else if (z == 14)
    {
      siteTypes[i] = "Si3";
    }
    else if (z == 15)
    {
      siteTypes[i] = (deg >= 4uz) ? "P_3+5" : "P_3+3";
    }
    else if (z == 32)
    {
      siteTypes[i] = "Ge3";
    }
    else if (z == 33)
    {
      siteTypes[i] = "As3+3";
    }
    else if (z == 34)
    {
      siteTypes[i] = "Se3+2";
    }
    else if (z == 51)
    {
      siteTypes[i] = "Sb3+3";
    }
    else if (z == 52)
    {
      siteTypes[i] = "Te3+2";
    }
  }

  // Trimer open-site octahedral metal map (desolvated 5-coordinate & solvated 6-coordinate M3(mu3-O) SBUs).
  static const std::map<std::string, std::string> kTrimerOctahedralMetalTypes = {
      {"Ti", "Ti6+4"}, {"Al", "Al6+3"}, {"Sc", "Sc6+3"}, {"V", "V_6+3"},
      {"Cr", "Cr6f3"}, {"Fe", "Fe6+3"}, {"Ga", "Ga6f3"}, {"In", "In6f3"}};

  for (std::size_t i = 0; i < nAtoms; ++i)
  {
    const std::size_t z = sites[i].atomicNumber;
    if (!isMetalAtomicNumber(z)) continue;

    // Set metal-neighbor bond orders (M-M = 0.25, M-O = 0.5) per UFF4MOF.
    bool hasMu3Oxo = false;
    bool hasMu4Oxo = false;
    for (std::size_t eIdx : adjEdges[i])
    {
      const std::size_t nb = otherEndpoint(eIdx, i);
      if (siteTypes[nb] == "O_2_z") hasMu3Oxo = true;
      if (siteTypes[nb] == "O_3_f") hasMu4Oxo = true;
      // The hMOF Cr3F building block has a terminal Cr-F single bond.
      if (hmof && z == 24 && sites[nb].atomicNumber == 9 && adjEdges[nb].size() == 1uz)
        edges[eIdx].order = 1.0;
      else if (!edges[eIdx].orderFromCif || (hmof && sites[nb].atomicNumber == 8))
      {
        const std::size_t nbZ = sites[nb].atomicNumber;
        if (isMetalAtomicNumber(nbZ))
          edges[eIdx].order = 0.25;
        else if (nbZ == 7 || nbZ == 8 || nbZ == 9 || nbZ == 15 || nbZ == 16 || nbZ == 17 || nbZ == 34 || nbZ == 35 ||
                 nbZ == 53)
          edges[eIdx].order = 0.5;
      }
    }

    if (!siteTypes[i].empty()) continue;

    const std::string& el = sites[i].element;
    const std::size_t deg = adjEdges[i].size();

    if (el == "Zn" && deg == 4uz &&
        std::ranges::all_of(adjEdges[i], [&](std::size_t e) { return porphyrinN[otherEndpoint(e, i)]; }))
    {
      siteTypes[i] = "Zn4+2";
      for (std::size_t e : adjEdges[i]) edges[e].order = 1.0;
      continue;
    }
    if (el == "Zn" && deg == 4uz && hasMu4Oxo)
    {
      siteTypes[i] = "Zn3f2";  // Zn4O tetrahedral SBU (e.g. IRMOF-1 / MOF-5)
      continue;
    }
    if (hasMu3Oxo && (deg == 5uz || deg == 6uz))
    {
      const auto itTri = kTrimerOctahedralMetalTypes.find(el);
      if (itTri != kTrimerOctahedralMetalTypes.end() && uffDb.contains(itTri->second))
      {
        siteTypes[i] = itTri->second;
        continue;
      }
      if (el == "Mg" && uffDb.contains("Mg6"))
      {
        // TiMg2(mu3-O) carboxylate nodes use the framework Mg6f3 radius.
        // Preserve the generic Mg type for other environments and honor CIF types.
        bool tiMg2 = false;
        for (std::size_t eIdx : adjEdges[i])
        {
          const std::size_t oxo = otherEndpoint(eIdx, i);
          if (siteTypes[oxo] != "O_2_z" || adjEdges[oxo].size() != 3uz) continue;
          std::size_t nTi = 0, nMg = 0;
          for (std::size_t mEdge : adjEdges[oxo])
          {
            const std::size_t zMetal = sites[otherEndpoint(mEdge, oxo)].atomicNumber;
            if (zMetal == 22) ++nTi;
            if (zMetal == 12) ++nMg;
          }
          if (nTi == 1uz && nMg == 2uz) tiMg2 = true;
        }
        siteTypes[i] = (tiMg2 && uffDb.contains("Mg6f3")) ? "Mg6f3" : "Mg6";
        continue;
      }
    }

    const std::string prefix = (el.size() == 1uz) ? (el + "_") : el;
    std::vector<std::string> candidates;
    if (deg <= 2uz)
    {
      candidates = {prefix + "1f1", prefix + "1+1", prefix + "1+2", el};
    }
    else if (deg == 3uz)
    {
      candidates = {prefix + "2f2", prefix + "3+3", prefix + "3+2", prefix + "3"};
    }
    else if (deg == 4uz)
    {
      std::array<std::pair<double3, int3>, 4> nbCoords{};
      for (std::size_t k = 0; k < 4; ++k)
      {
        const std::size_t eIdx = adjEdges[i][k];
        const std::size_t nb = otherEndpoint(eIdx, i);
        nbCoords[k] = {sites[nb].fractPos, shiftNeighborFromNode(eIdx, i)};
      }
      if (isCoplanarFourCoordinate(cell, sites[i].fractPos, nbCoords))
      {
        candidates = {prefix + "4f2", prefix + "4+2", prefix + "3f2", prefix + "3+2"};
      }
      else
      {
        candidates = {prefix + "3f2", prefix + "3+2", prefix + "3+4", prefix + "3+3", prefix + "3+1", el + "3"};
      }
    }
    else if (deg == 5uz)
    {
      candidates = {prefix + "4+2", prefix + "4f2", prefix + "6f3", prefix + "6+3",
                    prefix + "6+2", prefix + "6+4", el + "6"};
    }
    else if (deg == 6uz)
    {
      candidates = {prefix + "6f3", prefix + "6+3", prefix + "6+2", prefix + "6+4", prefix + "6+5",
                    prefix + "6+6", el + "6",       prefix + "4f2", prefix + "4+2", prefix + "4+3"};
    }
    else
    {
      candidates = {prefix + "8f4", prefix + "6f3", prefix + "6+4", prefix + "6+3", prefix + "6+2",
                    prefix + "6+5", prefix + "6+6", el + "6",       prefix + "4f2", prefix + "4+2",
                    prefix + "4+3", prefix + "3f4", prefix + "3+4"};
    }

    for (const std::string& cand : candidates)
    {
      if (uffDb.contains(cand))
      {
        siteTypes[i] = cand;
        break;
      }
    }
  }

  // Fallback lookup if any exotic element did not match a specific coordination suffix.
  for (std::size_t i = 0; i < nAtoms; ++i)
  {
    if (!siteTypes[i].empty() && uffDb.contains(siteTypes[i])) continue;
    const std::string& el = sites[i].element;
    for (const auto& [k, v] : uffDb)
    {
      if (k == "Du") continue;
      if (inferElementFromUffType(k, v) == el)
      {
        siteTypes[i] = k;
        break;
      }
    }
    if (siteTypes[i].empty())
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd][CIF]: could not assign UFF4MOF atom type for atom {} (element '{}') in '{}'",
                      i + 1, el, sourceLabel));
    }
  }

  // Apply JSON atom_type_overrides (by "element:X", CIF site label, or 1-based atom index).
  if (ov.is_object() && ov.contains("atom_type_overrides") && ov.at("atom_type_overrides").is_object())
  {
    for (const auto& [selector, targetVal] : ov.at("atom_type_overrides").items())
    {
      const std::string newType = targetVal.get<std::string>();
      if (!uffDb.contains(newType))
      {
        throw std::invalid_argument(std::format(
            "[FrenkelLadd][CIF]: atom_type_overrides target '{}' is not in UFF4MOF database (define it in 'atom_types' "
            "first)",
            newType));
      }
      if (selector.starts_with("element:"))
      {
        const std::string elTarget = selector.substr(8);
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (sites[i].element == elTarget) siteTypes[i] = newType;
        }
      }
      else if (selector.starts_with("type:"))
      {
        const std::string prevTarget = selector.substr(5);
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (siteTypes[i] == prevTarget) siteTypes[i] = newType;
        }
      }
      else
      {
        bool matchedLabel = false;
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (sites[i].cifLabel == selector)
          {
            siteTypes[i] = newType;
            matchedLabel = true;
          }
        }
        if (!matchedLabel)
        {
          std::size_t oneBasedId = 0;
          const auto [ptr, ec] = std::from_chars(selector.data(), selector.data() + selector.size(), oneBasedId);
          if (ec == std::errc{} && ptr == selector.data() + selector.size() && oneBasedId >= 1uz &&
              oneBasedId <= nAtoms)
          {
            siteTypes[oneBasedId - 1uz] = newType;
          }
        }
      }
    }
  }

  // 5. Build deterministic lexicographically-sorted 1-based LAMMPS atom types, masses, and LJ pair parameters.
  std::set<std::string> uniqueTypeSet(siteTypes.begin(), siteTypes.end());
  std::vector<std::string> atomTypeNamesById{""};
  std::map<std::string, std::size_t> typeNameToId;
  for (const std::string& tName : uniqueTypeSet)
  {
    const std::size_t id = atomTypeNamesById.size();
    atomTypeNamesById.push_back(tName);
    typeNameToId[tName] = id;
  }

  FLCifBuildResult out{};
  out.siteTypeNames = siteTypes;
  out.siteElementSymbols.resize(nAtoms);
  for (std::size_t i = 0; i < nAtoms; ++i) out.siteElementSymbols[i] = sites[i].element;
  out.atomTypeNamesById = atomTypeNamesById;

  FLLammpsDataFile& data = out.data;
  FLForceFieldParameters& ff = out.ffParams;
  data.headerComment = std::format("Generated by RASPA3 Frenkel-Ladd CIF/UFF4MOF builder from {}", sourceLabel);
  data.atomTypes = atomTypeNamesById.size() - 1uz;
  data.cell = cell;

  ff.cutoffA = opts.cutoffA;
  ff.geometricMixing = opts.geometricMixing;
  ff.shiftPotential = opts.shiftPotential;
  ff.tailCorrection = opts.tailCorrection;
  ff.coulombStyle = opts.coulombStyle;
  ff.coulombCutoffA = opts.coulombCutoffA;
  ff.coulombAlpha = opts.coulombAlpha;
  ff.dielectric = opts.dielectric;
  ff.specialLJ = opts.specialLJ;
  ff.specialCoulomb = opts.specialCoulomb;

  const double twoPowMinusOneSixth = std::pow(2.0, -1.0 / 6.0);
  for (std::size_t typeId = 1; typeId <= data.atomTypes; ++typeId)
  {
    const std::string& tName = atomTypeNamesById[typeId];
    const FLUff4MofAtomParams& p = uffDb.at(tName);
    double massU = 0.0;
    if (p.customMassU.has_value())
    {
      massU = *p.customMassU;
    }
    else
    {
      const std::string el = inferElementFromUffType(tName, p);
      const std::size_t z = PredefinedElements::atomicNumberData.at(el);
      massU = PredefinedElements::predefinedElements[z]._mass;
    }
    data.masses[typeId] = massU;
    data.typeLabels[typeId] = tName;
    ff.masses[typeId] = massU;
    ff.pairSelf[typeId] = FLPairSelfCoeff{p.d1KcalMol, p.x1A * twoPowMinusOneSixth};
  }

  // Apply optional pair_overrides (self or cross LJ overrides).
  if (ov.is_object() && ov.contains("pair_overrides") && ov.at("pair_overrides").is_array())
  {
    for (const nlohmann::json& rule : ov.at("pair_overrides"))
    {
      if (!rule.is_object() || !rule.contains("types") || !rule.at("types").is_array() ||
          rule.at("types").size() != 2uz)
      {
        throw std::invalid_argument("[FrenkelLadd][CIF]: each pair_overrides entry requires 'types': [typeA, typeB]");
      }
      const std::string patA = rule.at("types")[0].get<std::string>();
      const std::string patB = rule.at("types")[1].get<std::string>();
      const double eps = rule.at("epsilon").get<double>();
      const double sig = rule.at("sigma").get<double>();
      if (eps < 0.0 || !(sig > 0.0))
      {
        throw std::invalid_argument("[FrenkelLadd][CIF]: invalid epsilon/sigma in pair_overrides");
      }
      for (std::size_t idA = 1; idA <= data.atomTypes; ++idA)
      {
        for (std::size_t idB = idA; idB <= data.atomTypes; ++idB)
        {
          const std::string& tA = atomTypeNamesById[idA];
          const std::string& tB = atomTypeNamesById[idB];
          const bool match = (typeMatchesPattern(tA, patA, uffDb) && typeMatchesPattern(tB, patB, uffDb)) ||
                             (typeMatchesPattern(tA, patB, uffDb) && typeMatchesPattern(tB, patA, uffDb));
          if (!match) continue;
          if (idA == idB)
          {
            ff.pairSelf[idA] = FLPairSelfCoeff{eps, sig};
          }
          else
          {
            ff.pairCross[{idA, idB}] = FLPairSelfCoeff{eps, sig};
          }
        }
      }
    }
  }

  // Apply optional JSON charge_overrides and optional charge neutralization.
  std::vector<double> finalCharges(nAtoms, 0.0);
  for (std::size_t i = 0; i < nAtoms; ++i) finalCharges[i] = sites[i].charge;
  if (ov.is_object() && ov.contains("charge_overrides") && ov.at("charge_overrides").is_object())
  {
    for (const auto& [selector, qJson] : ov.at("charge_overrides").items())
    {
      const double qVal = qJson.get<double>();
      if (!isFiniteValue(qVal))
      {
        throw std::invalid_argument("[FrenkelLadd][CIF]: non-finite charge in charge_overrides");
      }
      if (selector.starts_with("element:"))
      {
        const std::string elTarget = selector.substr(8);
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (sites[i].element == elTarget) finalCharges[i] = qVal;
        }
      }
      else if (selector.starts_with("type:"))
      {
        const std::string tTarget = selector.substr(5);
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (typeMatchesPattern(siteTypes[i], tTarget, uffDb)) finalCharges[i] = qVal;
        }
      }
      else
      {
        bool matchedLabel = false;
        for (std::size_t i = 0; i < nAtoms; ++i)
        {
          if (sites[i].cifLabel == selector)
          {
            finalCharges[i] = qVal;
            matchedLabel = true;
          }
        }
        if (!matchedLabel)
        {
          std::size_t oneBasedId = 0;
          const auto [ptr, ec] = std::from_chars(selector.data(), selector.data() + selector.size(), oneBasedId);
          if (ec == std::errc{} && ptr == selector.data() + selector.size() && oneBasedId >= 1uz &&
              oneBasedId <= nAtoms)
          {
            finalCharges[oneBasedId - 1uz] = qVal;
          }
        }
      }
    }
  }
  if (ov.is_object() && ov.value("neutralize_net_charge", false) && nAtoms > 0uz)
  {
    double netQ = 0.0;
    for (double q : finalCharges) netQ += q;
    const double shiftQ = netQ / static_cast<double>(nAtoms);
    for (double& q : finalCharges) q -= shiftQ;
  }

  bool hasAnyCharges = false;
  double netChargeE = 0.0;
  data.atoms.reserve(nAtoms);
  for (std::size_t i = 0; i < nAtoms; ++i)
  {
    FLAtomRecord atom{};
    atom.id = i + 1uz;
    atom.molecule = moleculeByAtom[i];
    atom.type = typeNameToId.at(siteTypes[i]);
    atom.charge = finalCharges[i];
    if (atom.charge != 0.0) hasAnyCharges = true;
    netChargeE += atom.charge;
    atom.position = cell.toCartesian(sites[i].fractPos);
    atom.image = int3(0, 0, 0);
    cell.wrapPositionAndUpdateImage(atom.position, atom.image);
    data.atoms.push_back(atom);
  }

  // O_2 also labels terminal carbonyl oxygen. Only an O-C(-O)-C group
  // with both oxygens bridging to metals belongs to the fitted carboxylate.
  std::vector<bool> carboxylateO(nAtoms, false);
  if (r2pFit != nullptr)
  {
    for (std::size_t i = 0; i < nAtoms; ++i)
    {
      if (sites[i].atomicNumber != 6 || adjEdges[i].size() != 3uz) continue;
      std::array<std::size_t, 3> oxygens{};
      std::size_t nO = 0, nC = 0;
      for (std::size_t ce : adjEdges[i])
      {
        const std::size_t o = otherEndpoint(ce, i);
        if (sites[o].atomicNumber == 6) ++nC;
        if (sites[o].atomicNumber != 8 || adjEdges[o].size() != 2uz) continue;
        if (std::ranges::any_of(adjEdges[o], [&](std::size_t oe)
                                { return isMetalAtomicNumber(sites[otherEndpoint(oe, o)].atomicNumber); }))
          oxygens[nO++] = o;
      }
      if (nO == 2uz && nC == 1uz) carboxylateO[oxygens[0]] = carboxylateO[oxygens[1]] = true;
    }
  }

  // 6. Compute UFF4MOF bond terms + apply R2-P and general bond_overrides.
  struct BondTypeKey
  {
    std::string tMin{};
    std::string tMax{};
    std::uint8_t style{};
    std::int64_t kQ{};
    std::int64_t r0Q{};
    std::int64_t p3Q{};
    std::int64_t p4Q{};
    auto operator<=>(const BondTypeKey&) const = default;
  };
  std::map<BondTypeKey, std::size_t> bondTypeMap;

  const nlohmann::json* generalBondOverrides =
      (ov.is_object() && ov.contains("bond_overrides") && ov.at("bond_overrides").is_array()) ? &ov.at("bond_overrides")
                                                                                              : nullptr;

  data.bonds.reserve(edges.size());
  for (std::size_t eIdx = 0; eIdx < edges.size(); ++eIdx)
  {
    GraphEdge& edge = edges[eIdx];
    const std::string& t1 = siteTypes[edge.u];
    const std::string& t2 = siteTypes[edge.v];
    const FLUff4MofAtomParams& p1 = uffDb.at(t1);
    const FLUff4MofAtomParams& p2 = uffDb.at(t2);

    if (generalBondOverrides != nullptr)
    {
      for (const nlohmann::json& rule : *generalBondOverrides)
      {
        if (!rule.is_object() || !rule.contains("types") || !rule.at("types").is_array() ||
            rule.at("types").size() != 2uz)
        {
          throw std::invalid_argument("[FrenkelLadd][CIF]: each bond_overrides entry requires 'types': [typeA, typeB]");
        }
        if (!rule.contains("bond_order")) continue;
        const auto& tArr = rule.at("types");
        const std::string patA = tArr[0].get<std::string>();
        const std::string patB = tArr[1].get<std::string>();
        if ((typeMatchesPattern(t1, patA, uffDb) && typeMatchesPattern(t2, patB, uffDb)) ||
            (typeMatchesPattern(t1, patB, uffDb) && typeMatchesPattern(t2, patA, uffDb)))
        {
          const double newOrder = rule.at("bond_order").get<double>();
          if (!isFiniteValue(newOrder) || !(newOrder > 0.0))
          {
            throw std::invalid_argument("[FrenkelLadd][CIF]: bond_overrides 'bond_order' must be positive finite");
          }
          edge.order = newOrder;
        }
      }
    }

    const double rbo = -0.1332 * (p1.r1A + p2.r1A) * std::log(edge.order);
    const double dSqrtChi = std::sqrt(std::max(0.0, p1.xiEn)) - std::sqrt(std::max(0.0, p2.xiEn));
    const double denomEn = p1.xiEn * p1.r1A + p2.xiEn * p2.r1A;
    const double ren = (denomEn > 1.0e-12) ? ((p1.r1A * p2.r1A * dSqrtChi * dSqrtChi) / denomEn) : 0.0;
    const double r0Uff = p1.r1A + p2.r1A + rbo - ren;
    if (!isFiniteValue(r0Uff) || !(r0Uff > 1.0e-6))
    {
      throw std::invalid_argument(
          std::format("[FrenkelLadd][CIF]: invalid UFF4MOF bond length r0={} for {}-{}", r0Uff, t1, t2));
    }
    const double kUff = 0.5 * 664.12 * (p1.z1Eff * p2.z1Eff) / (r0Uff * r0Uff * r0Uff);

    edge.r0UffA = r0Uff;
    edge.kUffKcalMolA2 = kUff;
    FLBondCoeff bc{kUff, r0Uff, FLBondStyle::Harmonic, 0.0, 0.0};

    // R2-P dry_fit.json bond overrides (preserving r0Uff in K_UFF and angle K_A per Sec. 3.3).
    if (r2pFit != nullptr)
    {
      auto applyR2PBond = [&](std::string_view key)
      {
        if (!r2pFit->contains(key)) return;
        const nlohmann::json& item = r2pFit->at(std::string(key));
        bc.r0A = item.at("q0").get<double>();
        bc.kKcalMolA2 = kUff * item.value("scale", 1.0);
      };
      const auto matchPair = [&](auto predA, auto predB) -> bool
      { return (predA(t1) && predB(t2)) || (predA(t2) && predB(t1)); };
      const auto isTi = [](std::string_view t) { return t.starts_with("Ti"); };
      const auto isO2z = [](std::string_view t) { return t == "O_2_z"; };
      const auto isO2 = [](std::string_view t) { return t == "O_2"; };
      const auto isCarboxC = [](std::string_view t) { return t == "C_R" || t == "C_2"; };

      if (matchPair(isTi, isO2z))
        applyR2PBond("Ti_mu3");
      else if (matchPair(isTi, isO2) && (carboxylateO[edge.u] || carboxylateO[edge.v]))
        applyR2PBond("Ti_carboxylate");
      else if (matchPair(isDivalentMIIUffType, isO2z))
        applyR2PBond("MII_mu3");
      else if (matchPair(isDivalentMIIUffType, isO2) && (carboxylateO[edge.u] || carboxylateO[edge.v]))
        applyR2PBond("MII_carboxylate");
      else if (matchPair(isCarboxC, isO2) && (carboxylateO[edge.u] || carboxylateO[edge.v]))
        applyR2PBond("CO");
    }

    // General JSON bond_overrides (last matching rule wins).
    if (generalBondOverrides != nullptr)
    {
      for (const nlohmann::json& rule : *generalBondOverrides)
      {
        if (!rule.is_object() || !rule.contains("types") || !rule.at("types").is_array() ||
            rule.at("types").size() != 2uz)
        {
          throw std::invalid_argument("[FrenkelLadd][CIF]: each bond_overrides entry requires 'types': [typeA, typeB]");
        }
        const std::string patA = rule.at("types")[0].get<std::string>();
        const std::string patB = rule.at("types")[1].get<std::string>();
        const bool matched = (typeMatchesPattern(t1, patA, uffDb) && typeMatchesPattern(t2, patB, uffDb)) ||
                             (typeMatchesPattern(t1, patB, uffDb) && typeMatchesPattern(t2, patA, uffDb));
        if (!matched) continue;
        if (rule.contains("match_bond_order") &&
            std::abs(edge.order - rule.at("match_bond_order").get<double>()) > 1.0e-3)
        {
          continue;
        }

        const std::string styleStr = rule.value("style", std::string("harmonic"));
        if (caseInSensStringCompare(styleStr, "harmonic"))
        {
          bc.style = FLBondStyle::Harmonic;
          bc.param3 = 0.0;
          bc.param4 = 0.0;
          const bool preserveDenom = rule.value("preserve_uff_k_denominator", true);
          if (rule.contains("r0")) bc.r0A = rule.at("r0").get<double>();
          if (rule.contains("q0")) bc.r0A = rule.at("q0").get<double>();
          if (rule.contains("k"))
          {
            bc.kKcalMolA2 = rule.at("k").get<double>();
          }
          else
          {
            const double baseK =
                preserveDenom ? kUff : (0.5 * 664.12 * (p1.z1Eff * p2.z1Eff) / (bc.r0A * bc.r0A * bc.r0A));
            const double scale = rule.contains("k_scale") ? rule.at("k_scale").get<double>() : rule.value("scale", 1.0);
            bc.kKcalMolA2 = baseK * scale;
          }
          if (!preserveDenom)
          {
            edge.r0UffA = bc.r0A;
          }
        }
        else if (caseInSensStringCompare(styleStr, "morse"))
        {
          bc.style = FLBondStyle::Morse;
          bc.r0A = rule.contains("r0") ? rule.at("r0").get<double>()
                                       : (rule.contains("q0") ? rule.at("q0").get<double>() : bc.r0A);
          const double d0 = rule.contains("d0") ? rule.at("d0").get<double>()
                                                : (rule.contains("D") ? rule.at("D").get<double>() : 70.0 * edge.order);
          if (!isFiniteValue(d0) || (!rule.contains("alpha") && !(d0 > 0.0)))
          {
            throw std::invalid_argument(
                "[FrenkelLadd][CIF]: morse bond_overrides requires positive finite 'd0' when 'alpha' is omitted");
          }
          // If alpha is omitted, match UFF harmonic curvature K = D0 * alpha^2 at r = r0 -> alpha = sqrt(K / D0).
          const double alpha = rule.contains("alpha") ? rule.at("alpha").get<double>() : std::sqrt(kUff / d0);
          if (!isFiniteValue(alpha) || !(alpha > 0.0))
          {
            throw std::invalid_argument("[FrenkelLadd][CIF]: morse bond_overrides 'alpha' must be positive finite");
          }
          bc.kKcalMolA2 = d0;
          bc.param3 = alpha;
          bc.param4 = 0.0;
        }
        else if (caseInSensStringCompare(styleStr, "quartic") || caseInSensStringCompare(styleStr, "class2"))
        {
          bc.style = FLBondStyle::Quartic;
          bc.r0A = rule.contains("r0") ? rule.at("r0").get<double>() : bc.r0A;
          bc.kKcalMolA2 = rule.contains("k2") ? rule.at("k2").get<double>() : kUff;
          bc.param3 = rule.value("k3", 0.0);
          bc.param4 = rule.value("k4", 0.0);
        }
        else
        {
          throw std::invalid_argument(std::format(
              "[FrenkelLadd][CIF]: unknown bond_overrides style '{}' (expected harmonic, morse, or quartic)",
              styleStr));
        }
      }
    }

    edge.finalCoeff = bc;
    const BondTypeKey key{std::min(t1, t2),
                          std::max(t1, t2),
                          static_cast<std::uint8_t>(bc.style),
                          quantizeDouble(bc.kKcalMolA2),
                          quantizeDouble(bc.r0A),
                          quantizeDouble(bc.param3),
                          quantizeDouble(bc.param4)};
    auto [itBT, inserted] = bondTypeMap.emplace(key, bondTypeMap.size() + 1uz);
    if (inserted)
    {
      ff.bonds[itBT->second] = bc;
    }
    data.bonds.push_back(FLBondedRecord{data.bonds.size() + 1uz, itBT->second, {edge.u + 1uz, edge.v + 1uz}});
  }
  data.bondTypes = ff.bonds.size();

  // 7. Enumerate and parameterize Angles (UFF4MOF + R2-P + general angle_overrides).
  struct AngleTypeKey
  {
    std::string tOuterMin{};
    std::string tCenter{};
    std::string tOuterMax{};
    std::uint8_t style{};
    int n{};
    std::int64_t kQ{};
    std::int64_t c0Q{};
    std::int64_t c1Q{};
    std::int64_t c2Q{};
    auto operator<=>(const AngleTypeKey&) const = default;
  };
  std::map<AngleTypeKey, std::size_t> angleTypeMap;

  const nlohmann::json* generalAngleOverrides =
      (ov.is_object() && ov.contains("angle_overrides") && ov.at("angle_overrides").is_array())
          ? &ov.at("angle_overrides")
          : nullptr;

  for (std::size_t b = 0; b < nAtoms; ++b)
  {
    if (adjEdges[b].size() < 2uz) continue;
    struct NeighborBondRef
    {
      std::size_t atom{};
      std::size_t edgeIdx{};
    };
    std::vector<NeighborBondRef> nbs;
    nbs.reserve(adjEdges[b].size());
    for (std::size_t eIdx : adjEdges[b])
    {
      nbs.push_back(NeighborBondRef{otherEndpoint(eIdx, b), eIdx});
    }
    std::ranges::sort(nbs, [](const NeighborBondRef& x, const NeighborBondRef& y) { return x.atom < y.atom; });

    const std::string& tB = siteTypes[b];
    const FLUff4MofAtomParams& pB = uffDb.at(tB);
    const char coordChar = (tB.size() >= 3uz) ? tB[2] : '1';

    for (std::size_t idx1 = 0; idx1 < nbs.size(); ++idx1)
    {
      for (std::size_t idx2 = idx1 + 1uz; idx2 < nbs.size(); ++idx2)
      {
        const std::size_t a = nbs[idx1].atom;
        const std::size_t c = nbs[idx2].atom;
        const std::string& tA = siteTypes[a];
        const std::string& tC = siteTypes[c];
        const FLUff4MofAtomParams& pA = uffDb.at(tA);
        const FLUff4MofAtomParams& pC = uffDb.at(tC);

        const double rAB = edges[nbs[idx1].edgeIdx].r0UffA;
        const double rBC = edges[nbs[idx2].edgeIdx].r0UffA;
        const double theta0Rad = pB.theta0Deg * kDegToRad;
        const double cosT0 = std::cos(theta0Rad);
        const double sinT0 = std::sin(theta0Rad);
        const double rAC = std::sqrt(std::max(1.0e-16, rAB * rAB + rBC * rBC - 2.0 * rAB * rBC * cosT0));

        const double kA = 664.12 * (pA.z1Eff * pC.z1Eff / std::pow(rAC, 5.0)) *
                          (3.0 * rAB * rBC * (1.0 - cosT0 * cosT0) - rAC * rAC * cosT0);

        FLAngleCoeff ac{};
        const bool isLinear = (coordChar == '1' || tB.size() < 3uz);
        const bool isTrigPlanar = (coordChar == 'R' || coordChar == '2');
        const bool isSqOrOct = (coordChar == '4' || coordChar == '6');
        const bool isTet90 = (coordChar == '3' && static_cast<int>(pB.theta0Deg) == 90);

        if (isLinear || isTrigPlanar || isSqOrOct || isTet90)
        {
          ac.style = FLAngleStyle::CosinePeriodic;
          ac.kOrC = 0.5 * kA;  // LAMMPS cosine/periodic multiplies internally by 2*C/n^2 -> E = (K_A/n^2)*[1 -
                               // B*(-1)^n*cos(n*theta)]
          if (isLinear)
          {
            ac.c0OrB = 1.0;
            ac.periodicityN = 1;
          }
          else if (isTet90)
          {
            ac.c0OrB = -1.0;
            ac.periodicityN = 2;
          }
          else if (isTrigPlanar)
          {
            ac.c0OrB = -1.0;
            ac.periodicityN = 3;
          }
          else
          {
            ac.c0OrB = 1.0;
            ac.periodicityN = 4;
          }
        }
        else
        {
          const double c2 = 1.0 / (4.0 * sinT0 * sinT0);
          const double c1 = -4.0 * c2 * cosT0;
          const double c0 = c2 * (2.0 * cosT0 * cosT0 + 1.0);
          ac.style = FLAngleStyle::Fourier;
          ac.kOrC = kA;
          ac.c0OrB = c0;
          ac.c1 = c1;
          ac.c2 = c2;
          ac.periodicityN = 1;
        }

        // R2-P dry_fit.json angle overrides: U(theta) = (0.5 * K_A * scale) * (cos(theta) - q0)^2.
        if (r2pFit != nullptr)
        {
          auto applyR2PAngle = [&](std::string_view key)
          {
            if (!r2pFit->contains(key)) return;
            const nlohmann::json& item = r2pFit->at(std::string(key));
            const double q0 = item.at("q0").get<double>();
            const double scale = item.value("scale", 1.0);
            ac = FLAngleCoeff::makeCosineSquared(0.5 * kA * scale, q0);
          };
          const auto matchOuter = [&](auto pred1, auto pred2) -> bool
          { return (pred1(tA) && pred2(tC)) || (pred1(tC) && pred2(tA)); };
          const auto isTi = [](std::string_view t) { return t.starts_with("Ti"); };
          const auto isO2z = [](std::string_view t) { return t == "O_2_z"; };
          const auto isO2 = [](std::string_view t) { return t == "O_2"; };
          const auto isCarboxC = [](std::string_view t) { return t == "C_R" || t == "C_2"; };

          if (isO2z(tB) && matchOuter(isTi, isDivalentMIIUffType))
            applyR2PAngle("alpha");
          else if (isO2z(tB) && isDivalentMIIUffType(tA) && isDivalentMIIUffType(tC))
            applyR2PAngle("beta");
          else if (isTi(tB) && matchOuter(isO2z, isO2))
            applyR2PAngle("mu_Ti_O");
          else if (isDivalentMIIUffType(tB) && matchOuter(isO2z, isO2))
            applyR2PAngle("mu_MII_O");
          else if (carboxylateO[b] && isO2(tB) && matchOuter(isTi, isCarboxC))
            applyR2PAngle("Ti_O_C");
          else if (carboxylateO[b] && isO2(tB) && matchOuter(isDivalentMIIUffType, isCarboxC))
            applyR2PAngle("MII_O_C");
          else if (carboxylateO[a] && carboxylateO[c] && isCarboxC(tB) && isO2(tA) && isO2(tC))
            applyR2PAngle("O_C_O");
        }

        // General JSON angle_overrides.
        bool skipAngle = false;
        if (generalAngleOverrides != nullptr)
        {
          for (const nlohmann::json& rule : *generalAngleOverrides)
          {
            if (!rule.is_object() || !rule.contains("types") || !rule.at("types").is_array() ||
                rule.at("types").size() != 3uz)
            {
              throw std::invalid_argument(
                  "[FrenkelLadd][CIF]: each angle_overrides entry requires 'types': [typeA, typeCenter, typeC]");
            }
            const std::string patA = rule.at("types")[0].get<std::string>();
            const std::string patB = rule.at("types")[1].get<std::string>();
            const std::string patC = rule.at("types")[2].get<std::string>();
            const bool matched = typeMatchesPattern(tB, patB, uffDb) &&
                                 ((typeMatchesPattern(tA, patA, uffDb) && typeMatchesPattern(tC, patC, uffDb)) ||
                                  (typeMatchesPattern(tA, patC, uffDb) && typeMatchesPattern(tC, patA, uffDb)));
            if (!matched) continue;

            const std::string styleStr = rule.value("style", std::string("cosine_squared"));
            if (rule.value("skip", false) || caseInSensStringCompare(styleStr, "none"))
            {
              skipAngle = true;
              continue;
            }
            skipAngle = false;

            if (caseInSensStringCompare(styleStr, "cosine_squared") ||
                caseInSensStringCompare(styleStr, "cosine/squared"))
            {
              const double q0 = rule.contains("q0") ? rule.at("q0").get<double>()
                                                    : std::cos(rule.value("theta0_deg", pB.theta0Deg) * kDegToRad);
              const double kVal =
                  rule.contains("k")
                      ? rule.at("k").get<double>()
                      : (0.5 * kA *
                         (rule.contains("k_scale") ? rule.at("k_scale").get<double>() : rule.value("scale", 1.0)));
              ac = FLAngleCoeff::makeCosineSquared(kVal, q0);
            }
            else if (caseInSensStringCompare(styleStr, "harmonic") ||
                     caseInSensStringCompare(styleStr, "harmonic_theta"))
            {
              const double thetaRad = rule.contains("theta0_rad")
                                          ? rule.at("theta0_rad").get<double>()
                                          : (rule.value("theta0_deg", pB.theta0Deg) * kDegToRad);
              double kRad2 = 0.0;
              if (rule.contains("k"))
              {
                kRad2 = rule.at("k").get<double>();
              }
              else if (rule.contains("k_deg"))
              {
                kRad2 = rule.at("k_deg").get<double>() / (kDegToRad * kDegToRad);
              }
              else
              {
                kRad2 = 0.5 * kA * rule.value("k_scale", 1.0);
              }
              ac = FLAngleCoeff::makeHarmonicTheta(kRad2, thetaRad);
            }
            else if (caseInSensStringCompare(styleStr, "cosine_periodic") ||
                     caseInSensStringCompare(styleStr, "cosine/periodic"))
            {
              ac.style = FLAngleStyle::CosinePeriodic;
              ac.kOrC = rule.contains("c") ? rule.at("c").get<double>() : (0.5 * kA * rule.value("k_scale", 1.0));
              ac.c0OrB = rule.value("b", ac.c0OrB);
              ac.periodicityN = rule.value("n", ac.periodicityN);
              if (ac.periodicityN < 1)
              {
                throw std::invalid_argument(
                    "[FrenkelLadd][CIF]: cosine_periodic angle_overrides requires integer n >= 1");
              }
              ac.c1 = 0.0;
              ac.c2 = 0.0;
            }
            else if (caseInSensStringCompare(styleStr, "fourier"))
            {
              ac.style = FLAngleStyle::Fourier;
              ac.kOrC = rule.contains("k") ? rule.at("k").get<double>() : (kA * rule.value("k_scale", 1.0));
              ac.c0OrB = rule.at("c0").get<double>();
              ac.c1 = rule.at("c1").get<double>();
              ac.c2 = rule.at("c2").get<double>();
              ac.periodicityN = 1;
            }
            else
            {
              throw std::invalid_argument(std::format(
                  "[FrenkelLadd][CIF]: unknown angle_overrides style '{}' (expected cosine_periodic, fourier, "
                  "cosine_squared, harmonic, or none)",
                  styleStr));
            }
          }
        }

        if (skipAngle) continue;

        const AngleTypeKey key{std::min(tA, tC),         tB,
                               std::max(tA, tC),         static_cast<std::uint8_t>(ac.style),
                               ac.periodicityN,          quantizeDouble(ac.kOrC),
                               quantizeDouble(ac.c0OrB), quantizeDouble(ac.c1),
                               quantizeDouble(ac.c2)};
        auto [itAT, inserted] = angleTypeMap.emplace(key, angleTypeMap.size() + 1uz);
        if (inserted)
        {
          ff.angles[itAT->second] = ac;
        }
        data.angles.push_back(FLBondedRecord{data.angles.size() + 1uz, itAT->second, {a + 1uz, b + 1uz, c + 1uz}});
      }
    }
  }
  data.angleTypes = ff.angles.size();

  // 8. Enumerate and parameterize Dihedrals (UFF4MOF + general dihedral_overrides).
  struct DihedralTypeKey
  {
    std::uint8_t style{};
    int signD{};
    int n{};
    std::int64_t k1Q{};
    std::int64_t k2Q{};
    std::int64_t k3Q{};
    std::int64_t k4Q{};
    auto operator<=>(const DihedralTypeKey&) const = default;
  };
  std::map<DihedralTypeKey, std::size_t> dihedralTypeMap;

  const nlohmann::json* generalDihedralOverrides =
      (ov.is_object() && ov.contains("dihedral_overrides") && ov.at("dihedral_overrides").is_array())
          ? &ov.at("dihedral_overrides")
          : nullptr;

  auto isSp2OrArom = [](Hybridization h) noexcept { return h == Hybridization::Sp2 || h == Hybridization::Aromatic; };
  auto isChalcogenHeavy = [](std::size_t z) noexcept { return z == 16 || z == 34 || z == 52 || z == 84; };

  for (std::size_t eIdx = 0; eIdx < edges.size(); ++eIdx)
  {
    const std::size_t b = edges[eIdx].u;
    const std::size_t c = edges[eIdx].v;
    if (adjEdges[b].size() < 2uz || adjEdges[c].size() < 2uz) continue;

    const std::size_t zB = sites[b].atomicNumber;
    const std::size_t zC = sites[c].atomicNumber;
    const bool metalAxis = isMetalAtomicNumber(zB) || isMetalAtomicNumber(zC);
    const std::string& tB = siteTypes[b];
    const std::string& tC = siteTypes[c];
    const FLUff4MofAtomParams& pB = uffDb.at(tB);
    const FLUff4MofAtomParams& pC = uffDb.at(tC);

    // Default UFF4MOF dihedral coefficient for central bond (b, c).
    std::optional<FLDihedralCoeff> defaultDc{};
    if (!metalAxis)
    {
      const double multiplicityM = static_cast<double>((adjEdges[b].size() - 1uz) * (adjEdges[c].size() - 1uz));
      double vBarrier = 0.0;
      double phi0Deg = 0.0;
      int nPer = 0;

      const bool allSp3 = (hyb[b] == Hybridization::Sp3 && hyb[c] == Hybridization::Sp3);
      // Match exact operator precedence of lammps_interface ForceFields.py line 3369:
      const bool allSp2 = (isSp2OrArom(hyb[b]) && hyb[c] == Hybridization::Sp2) ||
                          (hyb[c] == Hybridization::Aromatic && isSp2OrArom(hyb[b]));
      const bool mixedSp2Sp3 = (isSp2OrArom(hyb[b]) && hyb[c] == Hybridization::Sp3) ||
                               (hyb[b] == Hybridization::Sp3 && isSp2OrArom(hyb[c]));

      if (allSp3)
      {
        phi0Deg = 60.0;
        nPer = 3;
        double vi = pB.viKcalMol;
        double vj = pC.viKcalMol;
        if (zB == 8)
        {
          vi = 2.0;
          nPer = 2;
          phi0Deg = 90.0;
        }
        else if (isChalcogenHeavy(zB))
        {
          vi = 6.8;
          nPer = 2;
          phi0Deg = 90.0;
        }
        if (zC == 8)
        {
          vj = 2.0;
          nPer = 2;
          phi0Deg = 90.0;
        }
        else if (isChalcogenHeavy(zC))
        {
          vj = 6.8;
          nPer = 2;
          phi0Deg = 90.0;
        }
        vBarrier = std::sqrt(std::max(0.0, vi * vj));
      }
      else if (allSp2)
      {
        phi0Deg = 180.0;
        nPer = 2;
        vBarrier =
            5.0 * std::sqrt(std::max(0.0, pB.ujKcalMol * pC.ujKcalMol)) * (1.0 + 4.18 * std::log(edges[eIdx].order));
      }
      else if (mixedSp2Sp3)
      {
        phi0Deg = 180.0;
        nPer = 3;
        vBarrier = 2.0;
        if (hyb[c] == Hybridization::Sp3 && (zC == 8 || zC == 16 || zC == 34 || zC == 52))
        {
          nPer = 2;
          phi0Deg = 90.0;
        }
        else if (hyb[b] == Hybridization::Sp3 && (zB == 8 || zB == 16 || zB == 34 || zB == 52))
        {
          nPer = 2;
          phi0Deg = 90.0;
        }
        if (nPer == 2)
        {
          vBarrier =
              5.0 * std::sqrt(std::max(0.0, pB.ujKcalMol * pC.ujKcalMol)) * (1.0 + 4.18 * std::log(edges[eIdx].order));
        }
      }

      vBarrier /= multiplicityM;
      if (std::abs(vBarrier) > 1.0e-15 && nPer > 0)
      {
        const int signD = (std::cos(static_cast<double>(nPer) * phi0Deg * kDegToRad) > 0.0) ? -1 : 1;
        defaultDc = FLDihedralCoeff{0.5 * vBarrier, signD, nPer};
      }
    }

    if (!defaultDc.has_value() && generalDihedralOverrides == nullptr) continue;

    std::vector<std::size_t> bNeighbors;
    for (std::size_t be : adjEdges[b])
    {
      const std::size_t nb = otherEndpoint(be, b);
      if (nb != c) bNeighbors.push_back(nb);
    }
    std::vector<std::size_t> cNeighbors;
    for (std::size_t ce : adjEdges[c])
    {
      const std::size_t nb = otherEndpoint(ce, c);
      if (nb != b) cNeighbors.push_back(nb);
    }
    std::ranges::sort(bNeighbors);
    std::ranges::sort(cNeighbors);

    for (std::size_t a : bNeighbors)
    {
      for (std::size_t d : cNeighbors)
      {
        if (a == d) continue;
        const std::string& tA = siteTypes[a];
        const std::string& tD = siteTypes[d];

        std::optional<FLDihedralCoeff> dc = defaultDc;
        if (generalDihedralOverrides != nullptr)
        {
          for (const nlohmann::json& rule : *generalDihedralOverrides)
          {
            if (!rule.is_object() || !rule.contains("types") || !rule.at("types").is_array())
            {
              throw std::invalid_argument("[FrenkelLadd][CIF]: dihedral_overrides entry requires 'types' array");
            }
            const auto& tArr = rule.at("types");
            bool matched = false;
            if (tArr.size() == 2uz)
            {
              const std::string p1 = tArr[0].get<std::string>();
              const std::string p2 = tArr[1].get<std::string>();
              matched = (typeMatchesPattern(tB, p1, uffDb) && typeMatchesPattern(tC, p2, uffDb)) ||
                        (typeMatchesPattern(tB, p2, uffDb) && typeMatchesPattern(tC, p1, uffDb));
            }
            else if (tArr.size() == 4uz)
            {
              const std::string p1 = tArr[0].get<std::string>();
              const std::string p2 = tArr[1].get<std::string>();
              const std::string p3 = tArr[2].get<std::string>();
              const std::string p4 = tArr[3].get<std::string>();
              matched = (typeMatchesPattern(tA, p1, uffDb) && typeMatchesPattern(tB, p2, uffDb) &&
                         typeMatchesPattern(tC, p3, uffDb) && typeMatchesPattern(tD, p4, uffDb)) ||
                        (typeMatchesPattern(tA, p4, uffDb) && typeMatchesPattern(tB, p3, uffDb) &&
                         typeMatchesPattern(tC, p2, uffDb) && typeMatchesPattern(tD, p1, uffDb));
            }
            else
            {
              throw std::invalid_argument("[FrenkelLadd][CIF]: dihedral_overrides 'types' must have length 2 or 4");
            }
            if (!matched) continue;

            const std::string styleStr = rule.value("style", std::string("harmonic"));
            if (rule.value("skip", false) || caseInSensStringCompare(styleStr, "none"))
            {
              dc.reset();
              continue;
            }
            if (caseInSensStringCompare(styleStr, "harmonic"))
            {
              FLDihedralCoeff cur = dc.value_or(FLDihedralCoeff{0.0, -1, 2});
              cur.style = FLDihedralStyle::Harmonic;
              cur.k2KcalMol = 0.0;
              cur.k3KcalMol = 0.0;
              cur.k4KcalMol = 0.0;
              if (rule.contains("k"))
                cur.kKcalMol = rule.at("k").get<double>();
              else if (rule.contains("k_scale"))
                cur.kKcalMol *= rule.at("k_scale").get<double>();
              if (rule.contains("d")) cur.signD = rule.at("d").get<int>();
              if (rule.contains("n")) cur.periodicityN = rule.at("n").get<int>();
              if ((cur.signD != -1 && cur.signD != 1) || cur.periodicityN < 0)
              {
                throw std::invalid_argument(
                    "[FrenkelLadd][CIF]: harmonic dihedral_overrides requires d in {-1, 1} and n >= 0");
              }
              dc = cur;
            }
            else if (caseInSensStringCompare(styleStr, "opls"))
            {
              dc = FLDihedralCoeff::makeOpls(rule.value("k1", 0.0), rule.value("k2", 0.0), rule.value("k3", 0.0),
                                             rule.value("k4", 0.0));
            }
            else
            {
              throw std::invalid_argument(std::format(
                  "[FrenkelLadd][CIF]: unknown dihedral_overrides style '{}' (expected harmonic, opls, or none)",
                  styleStr));
            }
          }
        }

        if (!dc.has_value()) continue;
        const DihedralTypeKey key{static_cast<std::uint8_t>(dc->style),
                                  dc->signD,
                                  dc->periodicityN,
                                  quantizeDouble(dc->kKcalMol),
                                  quantizeDouble(dc->k2KcalMol),
                                  quantizeDouble(dc->k3KcalMol),
                                  quantizeDouble(dc->k4KcalMol)};
        auto [itDT, inserted] = dihedralTypeMap.emplace(key, dihedralTypeMap.size() + 1uz);
        if (inserted)
        {
          ff.dihedrals[itDT->second] = *dc;
        }
        data.dihedrals.push_back(
            FLBondedRecord{data.dihedrals.size() + 1uz, itDT->second, {a + 1uz, b + 1uz, c + 1uz, d + 1uz}});
      }
    }
  }
  data.dihedralTypes = ff.dihedrals.size();

  // 9. Enumerate and parameterize 3-axis Impropers (central atom first: (I, J, K, L), (I, K, L, J), (I, L, J, K)).
  struct ImproperTypeKey
  {
    std::uint8_t style{};
    std::int64_t kQ{};
    std::int64_t c0Q{};
    std::int64_t c1Q{};
    std::int64_t c2Q{};
    auto operator<=>(const ImproperTypeKey&) const = default;
  };
  std::map<ImproperTypeKey, std::size_t> improperTypeMap;

  const nlohmann::json* generalImproperOverrides =
      (ov.is_object() && ov.contains("improper_overrides") && ov.at("improper_overrides").is_array())
          ? &ov.at("improper_overrides")
          : nullptr;

  for (std::size_t center = 0; center < nAtoms; ++center)
  {
    if (adjEdges[center].size() != 3uz) continue;
    std::array<std::size_t, 3> nbs{otherEndpoint(adjEdges[center][0], center),
                                   otherEndpoint(adjEdges[center][1], center),
                                   otherEndpoint(adjEdges[center][2], center)};
    std::ranges::sort(nbs);

    const std::size_t zCenter = sites[center].atomicNumber;
    const std::string& tCenter = siteTypes[center];

    std::optional<FLImproperCoeff> icOpt{};
    if (zCenter == 6 || zCenter == 7 || zCenter == 8 || zCenter == 15 || zCenter == 33 || zCenter == 51 ||
        zCenter == 83)
    {
      if (tCenter == "N_3" || tCenter == "N_2" || tCenter == "N_R" || tCenter == "O_2" || tCenter == "O_R")
      {
        icOpt = FLImproperCoeff{6.0 / 3.0, 1.0, -1.0, 0.0, 0, FLImproperStyle::Fourier};
      }
      else if (tCenter == "P_3+3" || tCenter == "As3+3" || tCenter == "Sb3+3" || tCenter == "Bi3+3")
      {
        const double phiDeg =
            (tCenter == "P_3+3") ? 84.4339 : (tCenter == "As3+3" ? 86.9735 : (tCenter == "Sb3+3" ? 87.7047 : 90.0));
        const double phiRad = phiDeg * kDegToRad;
        const double c1 = -4.0 * std::cos(phiRad);
        const double c2 = 1.0;
        const double c0 = -c1 * std::cos(phiRad) + c2 * std::cos(2.0 * phiRad);
        icOpt = FLImproperCoeff{22.0 / 3.0, c0, c1, c2, 0, FLImproperStyle::Fourier};
      }
      else if (tCenter == "C_2" || tCenter == "C_R")
      {
        double koop = 6.0;
        for (std::size_t nb : nbs)
        {
          if (siteTypes[nb] == "O_2" && adjEdges[nb].size() == 1uz)
          {
            koop = 50.0;  // terminal carbonyl / aldehyde oxygen
            break;
          }
        }
        icOpt = FLImproperCoeff{koop / 3.0, 1.0, -1.0, 0.0, 0, FLImproperStyle::Fourier};
      }
    }

    if (generalImproperOverrides != nullptr)
    {
      for (const nlohmann::json& rule : *generalImproperOverrides)
      {
        if (!rule.is_object())
        {
          throw std::invalid_argument("[FrenkelLadd][CIF]: improper_overrides entry must be a JSON object");
        }
        const std::string patCenter = rule.value("center_type", std::string("*"));
        if (!typeMatchesPattern(tCenter, patCenter, uffDb)) continue;

        const std::string styleStr = rule.value("style", std::string("fourier"));
        if (rule.value("skip", false) || caseInSensStringCompare(styleStr, "none"))
        {
          icOpt.reset();
          continue;
        }
        if (caseInSensStringCompare(styleStr, "fourier"))
        {
          FLImproperCoeff cur = icOpt.value_or(FLImproperCoeff{2.0, 1.0, -1.0, 0.0, 0, FLImproperStyle::Fourier});
          cur.style = FLImproperStyle::Fourier;
          if (rule.contains("k"))
            cur.kKcalMol = rule.at("k").get<double>();
          else if (rule.contains("koop"))
            cur.kKcalMol = rule.at("koop").get<double>() / 3.0;
          else if (rule.contains("k_scale"))
            cur.kKcalMol *= rule.at("k_scale").get<double>();
          if (rule.contains("c0")) cur.c0 = rule.at("c0").get<double>();
          if (rule.contains("c1")) cur.c1 = rule.at("c1").get<double>();
          if (rule.contains("c2")) cur.c2 = rule.at("c2").get<double>();
          icOpt = cur;
        }
        else if (caseInSensStringCompare(styleStr, "umbrella_sin") || caseInSensStringCompare(styleStr, "umbrella"))
        {
          const double kVal = rule.at("k").get<double>();
          const double s0 = rule.value("s0", 1.0);
          icOpt = FLImproperCoeff::makeUmbrellaSin(kVal, s0);
        }
        else if (caseInSensStringCompare(styleStr, "harmonic") || caseInSensStringCompare(styleStr, "harmonic_angle"))
        {
          const double kRad2 = rule.at("k").get<double>();
          const double chi0Rad =
              rule.contains("chi0_rad") ? rule.at("chi0_rad").get<double>() : (rule.value("chi0_deg", 0.0) * kDegToRad);
          icOpt = FLImproperCoeff::makeHarmonicAngle(kRad2, chi0Rad);
        }
        else
        {
          throw std::invalid_argument(std::format(
              "[FrenkelLadd][CIF]: unknown improper_overrides style '{}' (expected fourier, umbrella_sin, harmonic, or "
              "none)",
              styleStr));
        }
      }
    }

    if (!icOpt.has_value()) continue;
    const ImproperTypeKey key{static_cast<std::uint8_t>(icOpt->style), quantizeDouble(icOpt->kKcalMol),
                              quantizeDouble(icOpt->c0), quantizeDouble(icOpt->c1), quantizeDouble(icOpt->c2)};
    auto [itIT, inserted] = improperTypeMap.emplace(key, improperTypeMap.size() + 1uz);
    if (inserted)
    {
      ff.impropers[itIT->second] = *icOpt;
    }
    const std::size_t impType = itIT->second;
    data.impropers.push_back(
        FLBondedRecord{data.impropers.size() + 1uz, impType, {center + 1uz, nbs[0] + 1uz, nbs[1] + 1uz, nbs[2] + 1uz}});
    data.impropers.push_back(
        FLBondedRecord{data.impropers.size() + 1uz, impType, {center + 1uz, nbs[1] + 1uz, nbs[2] + 1uz, nbs[0] + 1uz}});
    data.impropers.push_back(
        FLBondedRecord{data.impropers.size() + 1uz, impType, {center + 1uz, nbs[2] + 1uz, nbs[0] + 1uz, nbs[1] + 1uz}});
  }
  data.improperTypes = ff.impropers.size();

  nlohmann::json atomTypesSummary = nlohmann::json::array();
  for (std::size_t id = 1; id <= data.atomTypes; ++id)
  {
    std::size_t count = 0uz;
    for (const FLAtomRecord& a : data.atoms)
    {
      if (a.type == id) ++count;
    }
    atomTypesSummary.push_back({{"type_id", id},
                                {"uff4mof_type", atomTypeNamesById[id]},
                                {"mass_u", data.masses[id]},
                                {"count", count},
                                {"epsilon_kcal_mol", ff.pairSelf[id].epsilonKcalMol},
                                {"sigma_A", ff.pairSelf[id].sigmaA}});
  }

  const char* coulName =
      (ff.coulombStyle == FLCoulombStyle::Dsf)
          ? "dsf"
          : (ff.coulombStyle == FLCoulombStyle::Wolf ? "wolf"
                                                     : (ff.coulombStyle == FLCoulombStyle::Cut ? "cut" : "none"));
  out.summaryJson = {{"source_cif", std::string(sourceLabel)},
                     {"data_block", doc.blockName},
                     {"force_field", opts.forceFieldName},
                     {"symmetry_expanded", symmetryExpanded},
                     {"bond_perception", usedCifBondLoop ? "cif_geom_bond_loop" : "covalent_radii_periodic"},
                     {"subnetworks", numSubnetworks},
                     {"atoms", data.atoms.size()},
                     {"bonds", data.bonds.size()},
                     {"angles", data.angles.size()},
                     {"dihedrals", data.dihedrals.size()},
                     {"impropers", data.impropers.size()},
                     {"atom_types_count", data.atomTypes},
                     {"bond_types_count", data.bondTypes},
                     {"angle_types_count", data.angleTypes},
                     {"dihedral_types_count", data.dihedralTypes},
                     {"improper_types_count", data.improperTypes},
                     {"cutoff_A", ff.cutoffA},
                     {"mixing_rule", ff.geometricMixing ? "geometric" : "lorentz_berthelot"},
                     {"shift_potential", ff.shiftPotential},
                     {"coulomb_style", coulName},
                     {"has_partial_charges", hasAnyCharges},
                     {"net_charge_e", netChargeE},
                     {"special_lj", ff.specialLJ},
                     {"special_coul", ff.specialCoulomb},
                     {"hmof_typing", hmof},
                     {"r2p_fit_applied", r2pFit != nullptr},
                     {"atom_types", std::move(atomTypesSummary)}};

  return out;
}

FLCifBuildResult buildFrameworkFromCIF(const std::filesystem::path& cifPath, const FLCifBuildOptions& options)
{
  std::ifstream file(cifPath, std::ios::binary);
  if (!file)
  {
    throw std::runtime_error(std::format("[FrenkelLadd][CIF]: cannot open CIF file '{}'", cifPath.string()));
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buildFrameworkFromCIFString(buffer.str(), options, cifPath.filename().string());
}
}  // namespace FrenkelLadd
