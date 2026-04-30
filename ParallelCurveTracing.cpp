#include <iostream>
#include <cmath>
#include <vector>
#include <utility>
#include <Eigen/Dense>
#include <omp.h>

//#define debug_mode

using namespace std;
using namespace Eigen;

// 定义方程组
std::function<VectorXd(const VectorXd&)> F = [](const VectorXd& x){
    VectorXd poly(3);
    // poly(0) = -6*pow(x(0),4)*x(1) -6*pow(x(0),3)*x(2)*x(3) -6*pow(x(0),2)*pow(x(2),2)*x(3)
    //  -7*pow(x(0),2)*x(2)*pow(x(3),2) + pow(x(1),5) + 4*pow(x(1),2)*pow(x(2),2)*x(3)
    //  +4*x(1)*pow(x(2),3)*x(3) -9*pow(x(2),2)*pow(x(3),3) - pow(x(3),5)
    //  -2*pow(x(0),2)*pow(x(1),2) -6*pow(x(0),2)*pow(x(2),2) -5*pow(x(0),2)*pow(x(3),2)
    //  -9*x(0)*pow(x(1),2)*x(3) +2*x(0)*x(1)*x(2)*x(3) -6*x(0)*pow(x(2),2)*x(3)
    //  +5*pow(x(1),2)*pow(x(3),2) +7*x(1)*pow(x(3),3) -2*x(0)*x(2) -2*x(0) +6*x(1);
    // poly(1) = -9*pow(x(0),2)*x(2)*pow(x(3),2) +5*x(0)*x(1)*pow(x(2),3) -2*x(0)*x(1)*pow(x(3),3)
    //  +pow(x(1),3)*pow(x(2),2) -6*pow(x(0),3)*x(3) +pow(x(0),2)*x(1)*x(3)
    //  +4*x(0)*x(1)*x(2)*x(3) -4*x(0)*pow(x(2),2)*x(3) +2*pow(x(1),4)
    //  -10*pow(x(1),2)*pow(x(2),2) -8*pow(x(0),2)*x(2) -10*x(0)*x(2)*x(3)
    //  -5*pow(x(2),2)*x(3) -6*pow(x(0),2) -8*x(0)*x(3) +8*x(2)*x(3) -5*x(1) -2*x(3);
    // poly(2) = 10*pow(x(0),4)*x(1) +2*pow(x(0),2)*x(1)*pow(x(2),2) +7*x(0)*x(1)*x(2)*pow(x(3),2)
    //  -6*x(0)*pow(x(2),4) +5*x(0)*pow(x(2),2)*pow(x(3),2) +3*pow(x(1),4)*x(3)
    //  -2*x(1)*pow(x(3),4) -3*pow(x(2),3)*pow(x(3),2) -2*pow(x(0),3)*x(3)
    //  +4*x(0)*x(1)*x(2)*x(3) +4*x(0)*x(1)*pow(x(3),2) -7*pow(x(1),3)*x(3)
    //  +5*pow(x(0),2)*x(2) -8*x(0)*x(1)*x(2) -5*pow(x(2),2)*x(3) -5*x(2)*pow(x(3),2)
    //  +4*x(0)*x(3) -8*pow(x(1),2) -pow(x(2),2) + x(2)*x(3);
    // poly(3) = 10*pow(x(0),2)*pow(x(2),3) + pow(x(0),2)*x(2)*pow(x(3),2) +7*x(0)*pow(x(1),4)
    //  +9*x(0)*pow(x(1),2)*pow(x(3),2) -5*x(0)*x(1)*pow(x(3),3) +3*x(0)*pow(x(3),4)
    //  +10*pow(x(1),4)*x(3) -7*x(1)*pow(x(2),2)*pow(x(3),2) +4*pow(x(2),4)*x(3)
    //  -6*pow(x(2),3)*pow(x(3),2) +pow(x(0),2)*x(1)*x(3) + x(0)*x(1)*pow(x(3),2)
    //  -8*pow(x(0),3) -3*x(0)*pow(x(2),2) +3*x(0)*x(2)*x(3) -2*x(0)*pow(x(3),2)
    //  +6*x(1)*pow(x(3),2) +5*pow(x(2),2);
    // poly(0) = -62*pow(x(3),5) + 87*pow(x(1),3)*x(2) - 56*pow(x(3),4) - 94*x(1)*x(3)*x(4) + 1544;
    // poly(1) = 80*pow(x(1),5) - 44*pow(x(2),5) - 82*pow(x(1),2)*pow(x(2),2) + 62*x(0)*pow(x(1),2) - 10*x(2)*x(3) + 10648;
    // poly(2) = 75*x(0)*pow(x(1),2)*pow(x(4),2) + 42*x(0)*pow(x(2),2)*x(3) - 50*x(0)*x(3)*pow(x(4),2) + 23*pow(x(1),3)*x(2) - 40*pow(x(0),2)*x(3) - 3344;
    // poly(3) = 44*pow(x(0),3)*x(2)*x(3) + 29*x(0)*x(1)*pow(x(2),3) + 98*x(0)*x(1)*pow(x(2),2)*x(4) + 87*x(1)*x(2)*x(3)*x(4) - 23*x(0)*x(1) - 14296;
    // poly(4) = 11*pow(x(0),2)*pow(x(4),2) - 49*x(0)*x(1)*x(2)*x(3) - 47*pow(x(1),4) + 40*x(1)*x(3)*pow(x(4),2) + 95*pow(x(1),2)*x(3) + 352;
    poly(0) = x(0)*x(0) - x(1)*x(1) - x(2)*x(2) - 2;
    poly(1) = x(0)*x(0) - x(2)*x(2) - 3;
    poly(2) = x(0)*x(0) - 4;
    return poly;
};

// 计算雅可比矩阵的零空间（用 QR 分解求解零空间）
// MatrixXd nullspace(const MatrixXd& matrix) {
//     FullPivLU<MatrixXd> lu(matrix);
//     return lu.kernel();
// }
MatrixXd nullspace(const MatrixXd& A) {
    JacobiSVD<MatrixXd> svd(A, ComputeFullV);
    VectorXd s = svd.singularValues();
    MatrixXd V = svd.matrixV();
   // 自适应容差，与矩阵规模和最大奇异值成比例
    double tol = std::max(A.rows(), A.cols()) 
                 * std::numeric_limits<double>::epsilon() 
                 * s(0);
    int r = 0;
    for (int i = 0; i < s.size(); ++i) {
        if (s(i) > tol) ++r;
    }
    return V.rightCols(A.cols() - r);
}

// 中心差分计算F(x)的雅可比矩阵
MatrixXd computeJacobian(const VectorXd& x, const std::function<VectorXd(const VectorXd&)>& F) {
    const double h = 1e-6;
    int m = x.size();
    VectorXd Fx = F(x);
    int n = Fx.size();
    MatrixXd J(n, m);

    for (int j = 0; j < m; ++j) {
        VectorXd xh = x;
        VectorXd xl = x;
        xh(j) += h;
        xl(j) -= h;
        J.col(j) = (F(xh) - F(xl)) / (2.0 * h);
    }
    return J;
}

    // 牛顿迭代函数
VectorXd newtonIteration(const VectorXd& point, const VectorXd& tangentDirection,
                        const std::function<VectorXd(const VectorXd&)>& F,
                        int maxIterations = 100, double tolerance = 1e-6) {
    VectorXd x = point;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        MatrixXd JF = computeJacobian(x, F);
        VectorXd delta = -JF.fullPivLu().solve(F(x));

        // 更新切平面上的点
        x += delta;
        if (delta.norm() < tolerance) {
            //cout << "NewtonMethod Converged in " << iteration + 1 << " iterations." << endl;
            break;
        }
    }
    return x;
}

// 多步追踪法
std::pair<int, Eigen::MatrixXd> multiStepTracking(const MatrixXd& initialPoint, int numEquations, int numVariables, 
                            int numSteps, double stepSize, 
                            const std::function<VectorXd(const VectorXd&)>& F, const MatrixXd& A, const int& dropIndex) {
    VectorXd norms = initialPoint.rowwise().norm();      
    int rootcount = (norms.array() > 1e-12).count();     // 统计已有根个数
    VectorXd currentPoint = initialPoint.row(0).transpose();
    MatrixXd newroot(200 , numVariables);
    newroot = initialPoint;
    VectorXd Point;
    for (int step = 0; step < numSteps; ++step) {
        MatrixXd JacobianMatrix = computeJacobian(currentPoint, F);
        MatrixXd extractJacobian = A * JacobianMatrix;
        #ifdef debug_mode
        cout<<"extractJacobian:"<<extractJacobian<<endl;
        #endif 

        // 计算雅可比矩阵的零空间，即切线方向
        VectorXd tangentDirection = -nullspace(extractJacobian).col(0);
        #ifdef debug_mode
        cout << "tangentdirection:" << tangentDirection << endl;
        #endif 

        // 沿切线方向移动一个步长
        currentPoint += stepSize * tangentDirection;

        // auto f = [F, tangentDirection, currentPoint, dropIndex](const VectorXd& x) {
        //     VectorXd G = F(x);
        //     int n = G.size();
        //     VectorXd poly(n); 
        //     // 保留除了 dropIndex 的所有分量
        //     int idx = 0;
        //     for (int i = 0; i < n; ++i) {
        //         if (i == dropIndex) continue;
        //         poly(idx++) = G(i);
        //     }
        //     poly(n - 1) = tangentDirection.dot(x - currentPoint);
        //     return poly;
        // };
        auto f = [F, tangentDirection, currentPoint, A](const VectorXd& x) {
            VectorXd G = A * F(x);
            VectorXd poly(G.size() + 1);
            poly.head(G.size()) = G;
            poly(G.size()) = tangentDirection.dot(x - currentPoint);
            return poly;
        };
        auto F1 = [F, A, dropIndex](const VectorXd& x) {//A*F再加上丢掉的dropindex方程组成的方程组
            VectorXd G = A * F(x);
            VectorXd poly(G.size() + 1);
            poly.head(G.size()) = G;
            poly(G.size()) = F(x)(dropIndex);
            return poly;
        };

        // 用牛顿迭代在切平面上找到与曲线交点的新解
        VectorXd intersectionPoint = newtonIteration(currentPoint, tangentDirection, f);
        VectorXd residual = F(intersectionPoint);
        // 输出当前点
        cout << "Intersection of Step " << step + 1 << ": (" << intersectionPoint.transpose() << ")" << endl;
        
        // 验证相交点残差，满足阈值则追踪新点
        if (residual.norm() < 100) {
            //cout << "residual of intersection:" << residual.norm() << ", possible root nearby!" << endl;
            Point = newtonIteration(intersectionPoint, tangentDirection, F);
            // 测试新点不会重复
            bool isDuplicate = false;
            for (int i = 0; i < rootcount; ++i) {
                if ((Point - newroot.row(i).transpose()).norm() < 0.01 || F(Point).norm() > 1e-6) {
                    isDuplicate = true;
                }
            }
            if (!isDuplicate) {
                //cout << "New root at step " << step + 1 << ": (" << Point.transpose() << ") Tracing converged!" << endl;
                newroot.row(rootcount) = Point.transpose();
                rootcount++;
            }
            else {
                //cout << "But repeat! Continue tracking." << endl;
            }
        }
        else{
            //cout << "no possible root nearby, continue tracking!" << endl;
        }
        currentPoint = intersectionPoint;
        //cout << rootcount <<endl;
    }
    return std::make_pair(rootcount, newroot);
}

int main() {

    int numEquations = 3;
    int numVariables = numEquations;
    // 初始猜测点
    MatrixXd initialPoint(15,numVariables);
    initialPoint.setZero();
    initialPoint.row(0) << 2, -1, 1;
    
    int numSteps = 20;
    double stepSize = 0.5;
    MatrixXd A(numEquations-1,numEquations);
    A << 1,-2,1,
         1,2,-2;

    // 存储所有找到的根（预留足够空间）
    MatrixXd knownRoots(200, numVariables);
    knownRoots.setZero();
    knownRoots.row(0) = initialPoint.row(0);
    int knownCount = 1;

    bool foundNew = false;
    int iteration = 0;

    do {
        foundNew = false;
        iteration++;
        cout << "==== Round " << iteration << " starts. ====" << endl;

        // 本轮 newly found roots 将写入这里（线程安全）
        MatrixXd newRoots(200, numVariables);
        newRoots.setZero();
        int newCount = 0;

        // 遍历当前已知点
        for (int idx = 0; idx < knownCount; ++idx) {
            MatrixXd seed(200, numVariables);
            seed.setZero();
            seed.row(0) = knownRoots.row(idx);

            // ===== 🔥 并行：每个 dropIndex 独立 =====
            #pragma omp parallel for schedule(dynamic)
            for (int dropIndex = 0; dropIndex < numEquations; ++dropIndex) {
                // 每个线程私有临时矩阵
                MatrixXd localRoots1, localRoots2;
                int cnt1, cnt2;
                // 正方向追踪
                tie(cnt1, localRoots1) =
                    multiStepTracking(seed, numEquations, numVariables,
                                      numSteps, stepSize, F, A, dropIndex);//在考虑Blending的情况下dropindex就没什么用了
                // 负方向追踪
                tie(cnt2, localRoots2) =
                    multiStepTracking(localRoots1, numEquations, numVariables,
                                      numSteps, -stepSize, F, A, dropIndex);
                // ===== 🔒 临界区：合并根 =====
                #pragma omp critical
                {
                    for (int r = 0; r < cnt2; ++r) {
                        bool repeated = false;
                        // ❗ 必须检查 newRoots 中所有已加入的根
                        for (int i = 0; i < newCount; ++i) {
                            if ((newRoots.row(i) - localRoots2.row(r)).norm() < 1e-3 || localRoots2.row(r).norm() < 1e-6) {
                                repeated = true;
                                break;
                            }
                        }
                        // 未重复 → 写入新根
                        if (!repeated) {
                            newRoots.row(newCount) = localRoots2.row(r);
                            newCount++;
                        }
                    }
                }
            }
        }
        // ===== 合并 newRoots 到 knownRoots =====
        if (newCount > knownCount) {
            foundNew = true;
            for (int i = knownCount; i < newCount; ++i) {
                knownRoots.row(i) = newRoots.row(i);
            }
            knownCount = newCount;
            //cout << knownCount << knownRoots.topRows(knownCount) <<endl;
        }
    } while (foundNew || iteration < knownCount);

    cout << "==== All branches tracing finished, total "
         << knownCount << " roots have found. ====" << endl;

    cout << "they are:" << knownRoots.topRows(knownCount) << endl;

    return 0;
}

//g++ -std=c++17 -I"D:/Microsoft VS Code/eigen-3.4.0" -fopenmp ParallelCurveTracing.cpp -o ParallelCurveTracing.exe
//./ParallelCurveTracing.exe
