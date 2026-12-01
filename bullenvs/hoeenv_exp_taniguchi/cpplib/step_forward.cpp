#include <iostream>
#include <string>
#include <cmath>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;


// 符号を返す
int sign(double v)
{
    return ((0 < v) - (v < 0));
}


template <typename T>
auto step_forward(
    py::array_t<T> state,
    py::array_t<T> updated,
    int blade_i_min,
    int blade_i_max,
    int blade_j,
    int blade_j_min,
    double blade_z,
    double As,
    double Md,
    double slide_dist,
    bool is_pushing_mode
    )
{
    const auto &state_buffer = state.request();
    const auto &shape = state_buffer.shape;
    
    // state_forward に state をコピー
    py::array_t<T> state_forward = py::array_t<T>(state_buffer);

    // updated_new に updated をコピー
    const auto &updated_buffer = updated.request();
    py::array_t<T> updated_new = py::array_t<T>(updated_buffer);

    int cut_dist = std::min(int(slide_dist/Md), int(shape[0]-blade_j-1));
    double cut_array[cut_dist][blade_i_max-blade_i_min] = {0};

    double grid_height;
    double cut_height;
    int cut_array_i;
    int cut_array_j;

    double As_rad = As * M_PI / 180;  //[rad]

    double cut_volume = 0;

    for (int j = blade_j; j < blade_j + cut_dist; j++){
        cut_array_j = j - blade_j;
        cut_height = blade_z + (j - blade_j) * Md * tan(As_rad);

        for (int i = blade_i_min; i < blade_i_max; i++){
            cut_array_i = i-blade_i_min;
            grid_height = *state_forward.data(j, i);
            
            if (cut_height < grid_height){
                //　すべり面よりグリッドが高い
                cut_array[cut_array_j][cut_array_i] = grid_height - cut_height;
                cut_volume += cut_array[cut_array_j][cut_array_i];
                
                *state_forward.mutable_data(j, i) = cut_height;
            }else{
                // すべり面よりグリッドが低い
                cut_array[cut_array_j][cut_array_i] = 0;
            }
            
        }
    }

    // stateを更新
    for (int j = blade_j; j < blade_j + cut_dist; j++){
        cut_array_j = j-blade_j;

        for (int i = blade_i_min; i < blade_i_max; i++){
            cut_array_i = i-blade_i_min;

            // 一マス前のグリッドに土砂を移動
            if (is_pushing_mode) {
                *state_forward.mutable_data(j+1, i) += cut_array[cut_array_j][cut_array_i];
            }

            if (cut_array[cut_array_j][cut_array_i] != 0){
                // updatedを更新
                for (int jd = -1; jd <= 1; jd++){
                    for (int id = -1; id <= 1; id++){
                        *updated_new.mutable_data(j+jd+1, i+id) = 1;
                    }
                }
            }
        }
    }

    return std::make_tuple(state_forward, updated_new, cut_volume*Md*Md);
}



PYBIND11_MODULE(step_forward, m) {
    m.def("step_forward", &step_forward<double>);
}