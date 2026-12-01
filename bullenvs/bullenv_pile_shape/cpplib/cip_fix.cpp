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
auto cip_fix(
    py::array_t<T> state_after_push,
    py::array_t<T> state_before_push,
    py::array_t<T> state_without_push
    )
{

    // stateのshapeを取得
    const auto &state_buffer = state_after_push.request();
    const auto &state_shape = state_buffer.shape;
    
    py::array_t<T> state_fixed{state_shape};
    
    for (int j = 0; j < state_shape[0]; j++){
        for (int i = 0; i < state_shape[1]; i++){
            if (*state_after_push.data(j, i) == *state_without_push.data(j, i)){
                // 土砂量の変化がないグリッド：cip前の値を参照
                *state_fixed.mutable_data(j, i) = *state_before_push.data(j, i);
            }else{
                // 土砂量の変化があるグリッド：cip後の値を参照
                *state_fixed.mutable_data(j, i) = *state_after_push.data(j, i);
            }
        }
    }
    
    return state_fixed;
}

PYBIND11_MODULE(cip_fix, m) {
    m.def("cip_fix", &cip_fix<double>);
}