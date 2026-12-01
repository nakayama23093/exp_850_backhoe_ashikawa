#include <iostream>
#include <string>
#include <cmath>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdio.h>
#include <time.h>

namespace py = pybind11;

int add(int x, int y) {
    return x + y;
}

template <typename T>
void modify_array_inplace(py::array_t<T> x, T a)
{
    const auto &buff_info = x.request();
    const auto &shape = buff_info.shape;
    
    for (auto i = 0; i < shape[0]; i++)
    {
        for (auto j = 0; j < shape[1]; j++)
        {
            *x.mutable_data(i, j) += a;
        }
    }
}


// 符号を返す
int sign(double v){
    return ((0 < v) - (v < 0));
}





template <typename T>
auto slopup(
    py::array_t<T> state,
    py::array_t<T> mask,
    py::array_t<T> updated,
    double repose_angle,
    double Md,
    int n_loop,
    double finish_update_volume
    )
{

    // stateのshapeを取得
    const auto &state_buffer = state.request();
    const auto &state_shape = state_buffer.shape;

    double kv = 0.2;
    double theta = tan(repose_angle * M_PI / 180) * Md;


    // state_slopup_array に state をコピー
    double state_slopup_array[state_shape[0]][state_shape[1]];
    for (int i = 0; i < state_shape[0]; i++){
        for (int j = 0; j < state_shape[1]; j++){
            state_slopup_array[i][j] = *state.data(i, j);
        }
    }

    // mask_array に mask をコピー
    bool mask_array[state_shape[0]][state_shape[1]];
    for (int i = 0; i < state_shape[0]; i++){
        for (int j = 0; j < state_shape[1]; j++){
            mask_array[i][j] = *mask.data(i, j);
        }
    }

    // updated_array に updated をコピー
    bool updated_array[state_shape[0]][state_shape[1]];
    for (int i = 0; i < state_shape[0]; i++){
        for (int j = 0; j < state_shape[1]; j++){
            updated_array[i][j] = *updated.data(i, j);
        }
    }

    double state_temp_array[state_shape[0]][state_shape[1]];


    if (n_loop==0){
        n_loop = 1000000;
    }

    int loop_count = 0;
    bool all_reposed = false;

    double m1, m2, m3, m4, m5, m6, m7, m8;

    double grid_height;

    while (loop_count < n_loop){
        loop_count++;
        double matmax = 0;

        // state_temp に state_slopup をコピー
        for (int i = 0; i < state_shape[0]; i++){
            for (int j = 0; j < state_shape[1]; j++){
                state_temp_array[i][j] = state_slopup_array[i][j];
            }
        }

        for (int j = 1; j < state_shape[0]-1; j++){
            for (int i = 1; i < state_shape[1]-1; i++){
                // py::print(updated_array[j][i]==1);
                if ((mask_array[j][i]==1) and (updated_array[j][i]==1)){

                    grid_height = state_temp_array[j][i];

                    if (mask_array[j+1][i] == 1){
                        m1 = (grid_height - state_temp_array[j+1][i]);
                        m1 = (fabs(m1)>theta)*(fabs(m1)-theta)*sign(m1);
                    }else{
                        m1 = 0;
                    }
                    if (mask_array[j-1][i] == 1){
                        m2 = (state_temp_array[j-1][i] - grid_height);
                        m2 = (fabs(m2)>theta)*(fabs(m2)-theta)*sign(m2);
                    }else{
                        m2 = 0;
                    }
                    state_slopup_array[j][i] += (m2 - m1) * kv;

                    if (mask_array[j][i+1] == 1){
                        m3 = (grid_height - state_temp_array[j][i+1]);
                        m3 = (fabs(m3)>theta)*(fabs(m3)-theta)*sign(m3);
                    }else{
                        m3 = 0;
                    }
                    if (mask_array[j][i-1] == 1){
                        m4 = (state_temp_array[j][i-1] - grid_height);
                        m4 = (fabs(m4)>theta)*(fabs(m4)-theta)*sign(m4);
                    }else{
                        m4 = 0;
                    }
                    state_slopup_array[j][i] += (m4 - m3) * kv;

                    if (mask_array[j+1][i+1] == 1){
                        m5 = (grid_height - state_temp_array[j+1][i+1]) / sqrt(2);
                        m5 = (fabs(m5)>theta)*(fabs(m5)-theta)*sign(m5);
                    }else{
                        m5 = 0;
                    }
                    if (mask_array[j-1][i-1] == 1){
                        m6 = (state_temp_array[j-1][i-1] - grid_height) / sqrt(2);
                        m6 = (fabs(m6)>theta)*(fabs(m6)-theta)*sign(m6);
                    }else{
                        m6 = 0;
                    }
                    state_slopup_array[j][i] += (m6 - m5) * kv;
                
                    if (mask_array[j+1][i-1] == 1){
                        m7 = (grid_height - state_temp_array[j+1][i-1]) / sqrt(2);
                        m7 = (fabs(m7)>theta)*(fabs(m7)-theta)*sign(m7);
                    }else{
                        m7 = 0;
                    }
                    if (mask_array[j-1][i+1] == 1){
                        m8 = (state_temp_array[j-1][i+1] - grid_height) / sqrt(2);
                        m8 = (fabs(m8)>theta)*(fabs(m8)-theta)*sign(m8);
                    }else{
                        m8 = 0;
                    }
                    state_slopup_array[j][i] += (m8 - m7) * kv;
                
                    if (m1==0 and m2==0 and m3==0 and m4==0 and m5==0 and m6==0 and m7==0 and m8==0){
                        updated_array[j][i] = 0;
                        //py::print("updated_array[j][i]: ", updated_array[j][i]);
                    }else{
                        matmax = std::max(matmax, fabs(grid_height - state_slopup_array[j][i]));
                        //py::print("matmax: ", matmax);
                        for (int jd = -1; jd <= 1; jd++){
                            for (int id = -1; id <= 1; id++){
                                updated_array[j+jd][i+id] = 1;
                            }
                        }
                    }
                }
            }

        }


        if (matmax < finish_update_volume){
            all_reposed = true;
            break;
        }
        
    }

    // state_slopup に state_slopup_array をコピ-
    py::array_t<T> state_slopup = py::array_t<T>(state_buffer);
    for (int j = 0; j < state_shape[0]; j++){
        for (int i = 0; i < state_shape[1]; i++){
            *state_slopup.mutable_data(j, i) = state_slopup_array[j][i];
        }
    }
    
    // updated_new に updated_array をコピ-
    py::array_t<T> updated_new = py::array_t<T>(state_buffer);
    for (int j = 0; j < state_shape[0]; j++){
        for (int i = 0; i < state_shape[1]; i++){
            *updated_new.mutable_data(j, i) = updated_array[j][i];
        }
    }
    
    return std::make_tuple(state_slopup, updated_new, all_reposed, loop_count);
}







template <typename T>
auto slopup_without_updated(
    py::array_t<T> state,
    py::array_t<T> mask,
    double repose_angle,
    double Md,
    int n_loop,
    double finish_update_volume
    )
{

    // stateのshapeを取得
    const auto &state_buffer = state.request();
    const auto &state_shape = state_buffer.shape;

    double kv = 0.2;
    double theta = tan(repose_angle * M_PI / 180) * Md;


    // state_slopup_array に state をコピー
    double state_slopup_array[state_shape[0]][state_shape[1]];
    for (int i = 0; i < state_shape[0]; i++)
    {
        for (int j = 0; j < state_shape[1]; j++)
        {
            state_slopup_array[i][j] = *state.data(i, j);
        }
    }

    // mask_array に mask をコピー
    bool mask_array[state_shape[0]][state_shape[1]];
    for (int i = 0; i < state_shape[0]; i++)
    {
        for (int j = 0; j < state_shape[1]; j++)
        {
            mask_array[i][j] = *mask.data(i, j);
        }
    }



    double state_temp_array[state_shape[0]][state_shape[1]];


    if (n_loop==0){
        n_loop = 1000000;
    }

    int loop_count = 0;
    bool all_reposed = false;

    double m1, m2, m3, m4, m5, m6, m7, m8;

    double grid_height;

    while (loop_count < n_loop){
        loop_count++;
        double matmax = 0;

        // state_temp に state_slopup をコピー
        for (int i = 0; i < state_shape[0]; i++)
        {
            for (int j = 0; j < state_shape[1]; j++)
            {
                state_temp_array[i][j] = state_slopup_array[i][j];
            }
        }

        for (int j = 1; j < state_shape[0]-1; j++){

            for (int i = 1; i < state_shape[1]-1; i++){
                if (mask_array[j][i]==1){

                    grid_height = state_temp_array[j][i];

                    if (mask_array[j+1][i] == 1){
                        m1 = (grid_height - state_temp_array[j+1][i]);
                        m1 = (fabs(m1)>theta)*(fabs(m1)-theta)*sign(m1);
                    }else{
                        m1 = 0;
                    }
                    if (mask_array[j-1][i] == 1){
                        m2 = (state_temp_array[j-1][i] - grid_height);
                        m2 = (fabs(m2)>theta)*(fabs(m2)-theta)*sign(m2);
                    }else{
                        m2 = 0;
                    }
                    state_slopup_array[j][i] += (m2 - m1) * kv;

                    if (mask_array[j][i+1] == 1){
                        m3 = (grid_height - state_temp_array[j][i+1]);
                        m3 = (fabs(m3)>theta)*(fabs(m3)-theta)*sign(m3);
                    }else{
                        m3 = 0;
                    }
                    if (mask_array[j][i-1] == 1){
                        m4 = (state_temp_array[j][i-1] - grid_height);
                        m4 = (fabs(m4)>theta)*(fabs(m4)-theta)*sign(m4);
                    }else{
                        m4 = 0;
                    }
                    state_slopup_array[j][i] += (m4 - m3) * kv;

                    if (mask_array[j+1][i+1] == 1){
                        m5 = (grid_height - state_temp_array[j+1][i+1]) / sqrt(2);
                        m5 = (fabs(m5)>theta)*(fabs(m5)-theta)*sign(m5);
                    }else{
                        m5 = 0;
                    }
                    if (mask_array[j-1][i-1] == 1){
                        m6 = (state_temp_array[j-1][i-1] - grid_height) / sqrt(2);
                        m6 = (fabs(m6)>theta)*(fabs(m6)-theta)*sign(m6);
                    }else{
                        m6 = 0;
                    }
                    state_slopup_array[j][i] += (m6 - m5) * kv;
                
                    if (mask_array[j+1][i-1] == 1){
                        m7 = (grid_height - state_temp_array[j+1][i-1]) / sqrt(2);
                        m7 = (fabs(m7)>theta)*(fabs(m7)-theta)*sign(m7);
                    }else{
                        m7 = 0;
                    }
                    if (mask_array[j-1][i+1] == 1){
                        m8 = (state_temp_array[j-1][i+1] - grid_height) / sqrt(2);
                        m8 = (fabs(m8)>theta)*(fabs(m8)-theta)*sign(m8);
                    }else{
                        m8 = 0;
                    }
                    state_slopup_array[j][i] += (m8 - m7) * kv;
                }
                // clock_t start = clock();
                matmax = std::max(matmax, fabs(grid_height - state_slopup_array[j][i]));
                // clock_t end = clock();
                // const double time = static_cast<double>(end - start) / CLOCKS_PER_SEC * 1000.0;
                // py::print("time %lf[ms] : ", time);
            }

        }

        if (matmax < finish_update_volume){
            all_reposed = true;
            break;
        }
        
    }

    // state_slopup に state_slopup_array をコピ-
    clock_t start = clock();
    py::array_t<T> state_slopup = py::array_t<T>(state_buffer);
    for (int j = 0; j < state_shape[0]; j++){
        for (int i = 0; i < state_shape[1]; i++){
            *state_slopup.mutable_data(j, i) = state_slopup_array[j][i];
        }
    }
    clock_t end = clock();
    const double time = static_cast<double>(end - start) / CLOCKS_PER_SEC * 1000.0;
    py::print("time %lf[ms] : ", time);
    return std::make_tuple(state_slopup, all_reposed, loop_count);
}












template <typename T>
auto slopup_numpy_direct(
    py::array_t<T> state,
    py::array_t<T> mask,
    double repose_angle,
    double Md,
    int n_loop,
    double finish_update_volume
    )
{
    const auto &buffer = state.request();
    const auto &shape = buffer.shape;

    double kv = 0.2;
    double theta = tan(repose_angle * M_PI / 180) * Md;

    // state_slopup に state をコピー
    py::array_t<T> state_slopup = py::array_t<T>(buffer);



    if (n_loop==0){
        n_loop = 1000000;
    }

    //py::print("n_loop: ", n_loop);

    int loop_count = 0;
    bool all_reposed = false;

    double m1, m2, m3, m4, m5, m6, m7, m8;

    double grid_height;

    while (loop_count < n_loop){
        loop_count++;
        double matmax = 0;

        // state_temp に state_slopup をコピー
        auto buffer = state_slopup.request(); 
        py::array_t<T> state_temp = py::array_t<T>(buffer);

        for (int j = 1; j < shape[0]-1; j++){

            for (int i = 1; i < shape[1]-1; i++){
                if (*mask.data(j, i)==1){

                    grid_height = *state_temp.data(j, i);

                    if (*mask.data(j+1, i) == 1){
                        m1 = (grid_height - *state_temp.data(j+1, i));
                        m1 = (fabs(m1)>theta)*(fabs(m1)-theta)*sign(m1);
                    }else{
                        m1 = 0;
                    }
                    if (*mask.data(j-1, i) == 1){
                        m2 = (*state_temp.data(j-1, i) - grid_height);
                        m2 = (fabs(m2)>theta)*(fabs(m2)-theta)*sign(m2);
                    }else{
                        m2 = 0;
                    }
                    *state_slopup.mutable_data(j, i) += (m2 - m1) * kv;

                    if (*mask.data(j, i+1) == 1){
                        m3 = (grid_height - *state_temp.data(j, i+1));
                        m3 = (fabs(m3)>theta)*(fabs(m3)-theta)*sign(m3);
                    }else{
                        m3 = 0;
                    }
                    if (*mask.data(j, i-1) == 1){
                        m4 = (*state_temp.data(j, i-1) - grid_height);
                        m4 = (fabs(m4)>theta)*(fabs(m4)-theta)*sign(m4);
                    }else{
                        m4 = 0;
                    }
                    *state_slopup.mutable_data(j, i) += (m4 - m3) * kv;

                    if (*mask.data(j+1, i+1) == 1){
                        m5 = (grid_height - *state_temp.data(j+1, i+1)) / sqrt(2);
                        m5 = (fabs(m5)>theta)*(fabs(m5)-theta)*sign(m5);
                    }else{
                        m5 = 0;
                    }
                    if (*mask.data(j-1, i-1) == 1){
                        m6 = (*state_temp.data(j-1, i-1) - grid_height) / sqrt(2);
                        m6 = (fabs(m6)>theta)*(fabs(m6)-theta)*sign(m6);
                    }else{
                        m6 = 0;
                    }
                    *state_slopup.mutable_data(j, i) += (m6 - m5) * kv;
                
                    if (*mask.data(j+1, i-1) == 1){
                        m7 = (grid_height - *state_temp.data(j+1, i-1)) / sqrt(2);
                        m7 = (fabs(m7)>theta)*(fabs(m7)-theta)*sign(m7);
                    }else{
                        m7 = 0;
                    }
                    if (*mask.data(j-1, i+1) == 1){
                        m8 = (*state_temp.data(j-1, i+1) - grid_height) / sqrt(2);
                        m8 = (fabs(m8)>theta)*(fabs(m8)-theta)*sign(m8);
                    }else{
                        m8 = 0;
                    }
                    *state_slopup.mutable_data(j, i) += (m8 - m7) * kv;
                }
                // clock_t start = clock();
                matmax = std::max(matmax, fabs(grid_height - *state_slopup.data(j, i)));
                // clock_t end = clock();
                // const double time = static_cast<double>(end - start) / CLOCKS_PER_SEC * 1000.0;
                // py::print("time %lf[ms] : ", time);
            }

        }

        if (matmax < finish_update_volume){
            all_reposed = true;
            break;
        }
        
    }

    return std::make_tuple(state_slopup, all_reposed, loop_count);
}

template <typename T>
auto slopup_classic(
    py::array_t<T> state,
    py::array_t<T> mask,
    double repose_angle,
    double Md,
    int n_loop,
    double finish_update_volume
    )
{
    const auto &buff_info = state.request();
    const auto &shape = buff_info.shape;

    double kv = 0.2;
    double theta = tan(repose_angle * M_PI / 180) * Md;


    int loop_count = 0;
    bool all_reposed = false;

    while (loop_count < n_loop){
        loop_count++;
        double matmax = 0;

        // state_temp に state をコピー
        auto buffer = state.request(); 
        py::array_t<T> state_temp = py::array_t<T>(buffer);

        double m1, m2, m3, m4, m5, m6, m7, m8;

        for (int j = 1; j < shape[0]-1; j++){
            for (int i = 1; i < shape[1]-1; i++){

                m1 = (*state_temp.data(j, i) - *state_temp.data(j+1, i))*(*mask.data(j+1, i))*(*mask.data(j, i));
                m1 = (fabs(m1)>theta)*(fabs(m1)-theta)*sign(m1);
                m2 = (*state_temp.data(j-1, i) - *state_temp.data(j, i))*(*mask.data(j-1, i))*(*mask.data(j, i));
                m2 = (fabs(m2)>theta)*(fabs(m2)-theta)*sign(m2);
                *state.mutable_data(j, i) += (m2 - m1) * kv;

                m3 = (*state_temp.data(j, i) - *state_temp.data(j, i+1))*(*mask.data(j, i+1))*(*mask.data(j, i));
                m3 = (fabs(m3)>theta)*(fabs(m3)-theta)*sign(m3);
                m4 = (*state_temp.data(j, i-1) - *state_temp.data(j, i))*(*mask.data(j, i-1))*(*mask.data(j, i));
                m4 = (fabs(m4)>theta)*(fabs(m4)-theta)*sign(m4);
                *state.mutable_data(j, i) += (m4 - m3) * kv;

                m5 = (*state_temp.data(j, i) - *state_temp.data(j+1, i+1))*(*mask.data(j+1, i+1))*(*mask.data(j, i))/sqrt(2.0);
                m5 = (fabs(m5)>theta)*(fabs(m5)-theta)*sign(m5);
                m6 = (*state_temp.data(j-1, i-1) - *state_temp.data(j, i))*(*mask.data(j-1, i-1))*(*mask.data(j, i))/sqrt(2.0);
                m6 = (fabs(m6)>theta)*(fabs(m6)-theta)*sign(m6);
                *state.mutable_data(j, i) += (m6 - m5) * kv;

                m7 = (*state_temp.data(j, i) - *state_temp.data(j+1, i-1))*(*mask.data(j+1, i-1))*(*mask.data(j, i))/sqrt(2.0);
                m7 = (fabs(m7)>theta)*(fabs(m7)-theta)*sign(m7);
                m8 = (*state_temp.data(j-1, i+1) - *state_temp.data(j, i))*(*mask.data(j-1, i+1))*(*mask.data(j, i))/sqrt(2.0);
                m8 = (fabs(m8)>theta)*(fabs(m8)-theta)*sign(m8);
                *state.mutable_data(j, i) += (m8 - m7) * kv;

                matmax = std::max(matmax, fabs(*state_temp.data(j, i) - *state.data(j, i)));
            }
        }

        if (matmax < finish_update_volume){
            all_reposed = true;
            break;
        }
        
    }
    return std::make_tuple(state, all_reposed, loop_count);
}



PYBIND11_MODULE(slopup, m) {
    m.def("slopup", &slopup<double>);
    //m.def("add", &add);
    //m.def("modify_array_inplace", &modify_array_inplace<double>);
    //m.def("slopup_without_updated", &slopup_without_updated<double>);
    //m.def("slopup_classic", &slopup_classic<double>);
    //m.def("slopup_numpy_direct", &slopup_numpy_direct<double>);
}