#include <iostream>
#include <cmath>
#include <vector>
#include <utility>
#include <Eigen/Dense>
#include <omp.h>

#define debug_mode

using namespace std;
using namespace Eigen;

// 定义方程组
std::function<VectorXd(const VectorXd&)> F = [](const VectorXd& x){
    VectorXd poly(3);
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

    //#pragma omp parallel for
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
                        int maxIterations = 1000, double tolerance = 1e-6) {
    VectorXd x = point;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        VectorXd delta = -computeJacobian(x,F).fullPivLu().solve(F(x));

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
    MatrixXd newroot(200,numVariables);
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
        cout << "tangentdirection:" << nullspace(extractJacobian) << endl;
        #endif 

        // 沿切线方向移动一个步长
        currentPoint += stepSize * tangentDirection;

        // 构建含切平面的方程组
        // auto f = [tangentDirection, currentPoint](const VectorXd& x) {
        // VectorXd poly(3);
        // poly(0) = tangentDirection.dot(x - currentPoint);
        // poly(1) = x(1) - pow(x(2), 3);
        // poly(2) = x(0) - x(1)*x(1);
        // return poly;
        // };
        auto f = [F, tangentDirection, currentPoint, A](const VectorXd& x) {
            VectorXd G = A * F(x);
            VectorXd poly(G.size() + 1);
            poly.head(G.size()) = G;
            poly(G.size()) = tangentDirection.dot(x - currentPoint);
            return poly;
        };

        // 用牛顿迭代在切平面上找到与曲线交点的新解
        VectorXd intersectionPoint = newtonIteration(currentPoint, tangentDirection, f);
        VectorXd residual = F(intersectionPoint);
        // 输出当前点
        cout << "Intersection of Step " << step + 1 << ": (" << intersectionPoint(0) << ", " << intersectionPoint(1) << ", " << intersectionPoint(2) << ")" << endl;
        
        // 验证相交点残差，满足阈值则追踪新点
        if (residual.norm() < 2) {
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
    initialPoint.row(0) << 2, -1, -1; 

    // 多步追踪法参数 
    int numSteps = 10; 
    double stepSize = 0.2; 
    MatrixXd A(numEquations-1 , numEquations);
    A << -1,-1,3,
         -1,-1,3;

    // 保存已知根的矩阵（预分配足够行） 
    MatrixXd knownRoots(10, numVariables); 
    knownRoots.setZero(); 
    // 将初始猜测作为第一个已知“根/种子” 
    knownRoots.row(0) = initialPoint.row(0); 
    int knownCount = 1; 
    int count = 0; 
    // 追踪队列：每次循环我们尝试用当前 knownRoots 的最后一个点进行追踪 
    bool foundNew = false; 
    int iteration = 0; 
    do { 
        foundNew = false; 
        // 每次循环前先清空标志 
        iteration++; 
        cout << "==== Round " << iteration << " track starts. ====" << endl; 
        // 遍历所有当前已知的点 
        for (int i = 0; i < knownCount; ++i) { 
            for (int dropIndex = 0; dropIndex < numEquations; ++dropIndex) { 
                // 正方向追踪 
                auto [count1, roots1] = multiStepTracking(knownRoots, numEquations, numVariables, numSteps, stepSize, F, A,dropIndex); 
                // 负方向追踪 
                auto [count2, roots2] = multiStepTracking(roots1, numEquations, numVariables, numSteps, -stepSize, F, A, dropIndex); 
                knownRoots = roots2; 
                count = count2; 
            } 
        } 
        if(count > knownCount){ 
            foundNew = true; 
            MatrixXd temp = knownRoots; 
            knownRoots.row(0) = temp.row(iteration); 
            knownRoots.row(iteration) = temp.row(0); 
        } 
        knownCount = count; 
    } 
    while (foundNew || iteration < knownCount); 
    cout << "==== All branches tracing finished, total " << knownCount << " roots have found. ====" << endl; 
    cout << "==== They are:" << knownRoots.topRows(knownCount) <<endl; 
    return 0;
}