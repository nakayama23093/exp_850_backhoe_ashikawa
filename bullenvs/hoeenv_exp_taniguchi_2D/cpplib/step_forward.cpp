#include <iostream>
#include <string>
#include <cmath>
#include <algorithm>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;


enum class StepMode {
    EXCAVATION = 0,
    PUSHING = 1,
    HYBRID = 2,
};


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
    StepMode mode,
    double bucket_capture_ratio,
    double max_bucket_inflow_volume,
    int j_direction,
    int push_forward_grid_offset,
    double mobilization_ratio
    )
{
    const auto &state_buffer = state.request();
    const auto &shape = state_buffer.shape;
    
    // state_forward に state をコピー
    py::array_t<T> state_forward = py::array_t<T>(state_buffer);

    // updated_new に updated をコピー
    const auto &updated_buffer = updated.request();
    py::array_t<T> updated_new = py::array_t<T>(updated_buffer);

    const int normalized_j_direction = j_direction < 0 ? -1 : 1;
    if (push_forward_grid_offset < 1){
        throw py::value_error("push_forward_grid_offset must be at least 1");
    }
    if (
        !std::isfinite(mobilization_ratio)
        || mobilization_ratio < 0.0
        || mobilization_ratio > 1.0
    ){
        throw py::value_error(
            "mobilization_ratio must be finite and in [0.0, 1.0]"
        );
    }
    const int max_cut_dist = normalized_j_direction > 0
        ? int(shape[0]) - blade_j - push_forward_grid_offset
        : blade_j - push_forward_grid_offset + 1;
    // S_dist/Md が数学的には整数でも、例えば 0.6/0.2 が
    // 2.999... になる場合に1グリッド短くならないよう補正する。
    const int requested_cut_dist = static_cast<int>(
        std::floor(slide_dist / Md + 1.0e-9)
    );
    const int cut_dist = std::max(
        0,
        std::min(requested_cut_dist, max_cut_dist)
    );
    const int cut_width = blade_i_max - blade_i_min;
    if (cut_dist <= 0 || cut_width <= 0){
        return std::make_tuple(
            state_forward,
            updated_new,
            0.0,
            0.0
        );
    }
    std::vector<double> cut_array(cut_dist * cut_width, 0.0);

    double grid_height;
    double cut_height;
    int cut_array_i;
    int cut_array_j;

    double As_rad = As * M_PI / 180;  //[rad]

    double cut_height_sum = 0;

    for (int cut_offset = 0; cut_offset < cut_dist; cut_offset++){
        const int j = blade_j + cut_offset * normalized_j_direction;
        cut_array_j = cut_offset;
        cut_height = blade_z + cut_offset * Md * tan(As_rad);

        for (int i = blade_i_min; i < blade_i_max; i++){
            cut_array_i = i-blade_i_min;
            grid_height = *state_forward.data(j, i);
            
            if (cut_height < grid_height){
                //　すべり面よりグリッドが高い
                // すべり面より上の潜在土量のうち、動員率分だけを
                // 地形から除去する。流入量と押出し量はこの同じ量を
                // 後段で分配するため、質量保存が維持される。
                const double potential_cut_amount = grid_height - cut_height;
                const double cut_amount =
                    potential_cut_amount * mobilization_ratio;
                cut_array[cut_array_j * cut_width + cut_array_i] = cut_amount;
                cut_height_sum += cut_amount;
                
                *state_forward.mutable_data(j, i) = grid_height - cut_amount;
            }
            
        }
    }

    /*
    target_bucket_inflow_volume:
        EXCAVATION -> すべてバケットへ流入
        PUSHING    -> すべて前方へ移動
        HYBRID     -> 指定比率分をバケットへ流入

    HYBRIDモードでは流入対象を刃先に近いcut_offsetから順番に
    割り当てる。同じcut_offset（ブレード幅方向）は左右非対称に
    ならないよう、行全体へ同じcapture ratioを適用する。
    */
    double capture_ratio = 0.0;
    if (mode == StepMode::EXCAVATION){
        capture_ratio = 1.0;
    }else if (mode == StepMode::HYBRID){
        capture_ratio = std::clamp(bucket_capture_ratio, 0.0, 1.0);
    }

    const double cell_area = Md * Md;
    const double total_cut_volume = cut_height_sum * cell_area;
    double target_bucket_inflow_volume =
        total_cut_volume * capture_ratio;
    if (
        mode == StepMode::HYBRID
        && max_bucket_inflow_volume >= 0.0
    ){
        target_bucket_inflow_volume = std::min(
            target_bucket_inflow_volume,
            max_bucket_inflow_volume
        );
    }
    target_bucket_inflow_volume = std::clamp(
        target_bucket_inflow_volume,
        0.0,
        total_cut_volume
    );

    double remaining_bucket_inflow_volume =
        target_bucket_inflow_volume;
    double bucket_inflow_volume = 0.0;
    double pushed_volume = 0.0;

    // 刃先位置(cut_offset=0)から遠方へ向かって流入量を割り当てる。
    for (int cut_offset = 0; cut_offset < cut_dist; cut_offset++){
        const int j = blade_j + cut_offset * normalized_j_direction;
        cut_array_j = cut_offset;

        double row_cut_height_sum = 0.0;
        for (int i = blade_i_min; i < blade_i_max; i++){
            cut_array_i = i - blade_i_min;
            row_cut_height_sum +=
                cut_array[cut_array_j * cut_width + cut_array_i];
        }
        const double row_cut_volume = row_cut_height_sum * cell_area;
        const double row_bucket_inflow_volume = std::min(
            std::max(remaining_bucket_inflow_volume, 0.0),
            row_cut_volume
        );
        const double row_capture_ratio = row_cut_volume > 0.0
            ? std::clamp(
                row_bucket_inflow_volume / row_cut_volume,
                0.0,
                1.0
            )
            : 0.0;

        for (int i = blade_i_min; i < blade_i_max; i++){
            cut_array_i = i - blade_i_min;
            const double cut_amount =
                cut_array[cut_array_j * cut_width + cut_array_i];
            const double captured_amount =
                cut_amount * row_capture_ratio;
            const double pushed_amount = cut_amount - captured_amount;

            // 流入しなかった土砂を設定したグリッド数だけ前方へ置く。
            const int target_j =
                j + push_forward_grid_offset * normalized_j_direction;
            if (pushed_amount > 0.0) {
                *state_forward.mutable_data(target_j, i) += pushed_amount;
            }

            bucket_inflow_volume += captured_amount * cell_area;
            pushed_volume += pushed_amount * cell_area;

            if (cut_amount != 0){
                // updatedを更新
                for (int jd = -1; jd <= 1; jd++){
                    for (int id = -1; id <= 1; id++){
                        const int updated_j = target_j + jd;
                        const int updated_i = i + id;
                        if (
                            0 <= updated_j && updated_j < int(shape[0])
                            && 0 <= updated_i && updated_i < int(shape[1])
                        ){
                            *updated_new.mutable_data(updated_j, updated_i) = 1;
                        }
                    }
                }
            }
        }
        remaining_bucket_inflow_volume = std::max(
            0.0,
            remaining_bucket_inflow_volume - row_bucket_inflow_volume
        );
    }

    return std::make_tuple(
        state_forward,
        updated_new,
        bucket_inflow_volume,
        pushed_volume
    );
}



PYBIND11_MODULE(step_forward, m) {
    py::enum_<StepMode>(m, "StepMode")
        .value("EXCAVATION", StepMode::EXCAVATION)
        .value("PUSHING", StepMode::PUSHING)
        .value("HYBRID", StepMode::HYBRID)
        .export_values();

    m.def(
        "step_forward",
        &step_forward<double>,
        py::arg("state"),
        py::arg("updated"),
        py::arg("blade_i_min"),
        py::arg("blade_i_max"),
        py::arg("blade_j"),
        py::arg("blade_j_min"),
        py::arg("blade_z"),
        py::arg("As"),
        py::arg("Md"),
        py::arg("slide_dist"),
        py::arg("mode"),
        py::arg("bucket_capture_ratio") = 1.0,
        py::arg("max_bucket_inflow_volume") = -1.0,
        py::arg("j_direction") = 1,
        py::arg("push_forward_grid_offset") = 2,
        py::arg("mobilization_ratio") = 1.0
    );
}
