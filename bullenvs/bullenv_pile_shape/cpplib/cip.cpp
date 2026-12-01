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
auto cip(
    py::array_t<T> state,
    double cip_direction
    )
{

    const double cipth = cip_direction * M_PI / 180; 

    const auto &buff_info = state.request();
    const auto &shape = buff_info.shape;
    py::array_t<T> state_cip{shape};

    int Nx = shape[1];
    int Ny = shape[0];

    double gx[Ny][Nx] = {0};
    double gy[Ny][Nx] = {0};

    //変数の定義
    int dx = 1;
    int dy = 1;
    double dij[2] = {0, 0};
    double r;
    double th;
    double px3;
    double py3;
    int iog = 0;
    int jog = 0;
    double xx;
    double yy;
    int iup = 0;
    int jup = 0;
    double Ddx;
    double Ddy;
    double c30, c20, c03, c02, tmp, c21, c12, c11, c[10];
    double E1 = 0;
    double E2 = 0;
    double E3 = 0;
    double E4 = 0;
    double F1 = 0;
    double F2 = 0;
    double G1 = 0;
    double G2 = 0;


    for (int j = 1; j <= shape[0]; j++){
        for (int i = 1; i <= shape[1]; i++){
            
            //回転中心との距離の差分
            dij[0] = i - (shape[1] / 2);
            dij[1] = j - (shape[0] / 2);

            //dijの大きさ
            r = hypot(dij[0], dij[1]);

            //回転中心とある座標との角度
            th = atan2(dij[1], dij[0]);

            //dijをxy成分に分解
            px3 = r * cos(th - cipth);
            py3 = r * sin(th - cipth);

            //回転した新座標系におけるグリッド点のうち、原点に近いグリッド点(小数点以下を切り捨てるため)
            iog = (int)(px3 / dx) + (Nx / 2);
            jog = (int)(py3 / dy) + (Ny / 2);

            //回転した新座標系における点(i, j)と、同点の近傍グリッドのうち原点に近いグリッド点との距離
            xx = px3 + (Nx / 2) - iog;
            yy = py3 + (Ny / 2) - jog;


            //以下、(iog, jog)を新座標系における、最近傍グリッドとする
            if ((yy + xx - 1 > 0) && px3 > 0 && py3 > 0)
            {
                iog = iog + 1;
                jog = jog + 1;
                xx = xx - 1;
                yy = yy - 1;
            }
            else if (yy + xx + 1 < 0 && px3 < 0 && py3 < 0)
            {
                iog = iog - 1;
                jog = jog - 1;
                xx = xx + 1;
                yy = yy + 1;
            }
            else if (yy - xx + 1 < 0 && px3 > 0 && py3 < 0)
            {
                iog = iog + 1;
                jog = jog - 1;
                xx = xx - 1;
                yy = yy + 1;
            }
            else if (yy - xx - 1 > 0 && px3 < 0 && py3 > 0)
            {
                iog = iog - 1;
                jog = jog + 1;
                xx = xx + 1;
                yy = yy - 1;
            }

            //座標外なら0にする
            if (iog <= 1 || Nx <= iog || jog <= 1 || Ny <= jog)
            {
                *state_cip.mutable_data(i - 1, j - 1) = 0;
                gx[i - 1][j - 1] = 0;
                gy[i - 1][j - 1] = 0;
                continue;
            }
            int ixsgn = 1;
            if (xx > 0)
            {
                ixsgn = -1;
            }
            int jysgn = 1;
            if (yy > 0)
            {
                jysgn = -1;
            }


            //新x軸方向上、1つとなりの座標(xxが正の時は+1)
            iup = iog - ixsgn;
            jup = jog - jysgn;

            Ddx = ixsgn * dx;
            Ddy = jysgn * dy;

            E1 = pow(Ddx, 3.0);
            E2 = pow(Ddx, 2.0);
            E3 = pow(Ddy, 3.0);
            E4 = pow(Ddy, 2.0);
            F1 = pow(xx, 3.0);
            F2 = pow(xx, 2.0);
            G1 = pow(yy, 3.0);
            G2 = pow(yy, 2.0);
            // G3 = pow(xx * yy, 2.0);

            //cip法の３次関数で使用する係数を決定
            c30 = ((gx[iup - 1][jog - 1] + gx[iog - 1][jog - 1]) * Ddx - 2 * (*state.data(iog - 1, jog - 1) - *state.data(iup - 1, jog - 1))) / E1;
            c20 = (3 * (*state.data(iup - 1, jog - 1) - *state.data(iog - 1, jog - 1)) + (gx[iup - 1][jog - 1] + 2 * gx[iog - 1][jog - 1]) * Ddx) / E2;
            c03 = ((gy[iog - 1][jup - 1] + gy[iog - 1][jog - 1]) * Ddy - 2 * (*state.data(iog - 1, jog - 1) - *state.data(iog - 1, jup - 1))) / E3;
            c02 = (3 * (*state.data(iog - 1, jup - 1) - *state.data(iog - 1, jog - 1)) + (gy[iog - 1][jup - 1] + 2 * gy[iog - 1][jog - 1]) * Ddy) / E4;
            tmp = *state.data(iog - 1, jog - 1) - *state.data(iog - 1, jup - 1) - *state.data(iup - 1, jog - 1) + *state.data(iup - 1, jup - 1);
            c21 = (-tmp - (gx[iog - 1][jup - 1] - gx[iog - 1][jog - 1]) * Ddx) / E2 / Ddy;
            c12 = (-tmp - (gy[iup - 1][jog - 1] - gy[iog - 1][jog - 1]) * Ddy) / Ddx / E4;
            c11 = -tmp / Ddx / Ddy - (gy[iup - 1][jog - 1] - gy[iog - 1][jog - 1]) / Ddx - (gx[iog - 1][jup - 1] - gx[iog - 1][jog - 1]) / Ddy;
            c[0] = c30;
            c[1] = c20;
            c[2] = gx[iog - 1][jog - 1];
            c[3] = c03;
            c[4] = c02;
            c[5] = gy[iog - 1][jog - 1];
            c[6] = c21;
            c[7] = c12;
            c[8] = c11;
            c[9] = *state.data(iog - 1, jog - 1);

            //3次関数で値を更新
            *state_cip.mutable_data(i - 1, j - 1) = (F1 * c[0] + F2 * c[1] + xx * c[2] + G1 * c[3] + G2 * c[4] + yy * c[5] + (F2 * yy) * c[6] + (xx * G2) * c[7] + (xx * yy) * c[8] + 1 * c[9]);

        }
       
    }
    return state_cip;
}

PYBIND11_MODULE(cip, m) {
    m.def("cip", &cip<double>);
}