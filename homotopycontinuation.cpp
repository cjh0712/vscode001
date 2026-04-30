#include <iostream>
#include <cmath>
#include <vector>
#include <Eigen/Dense>

using namespace Eigen;
using namespace std;

// 定义方程组
VectorXd F(const VectorXd& x) {
    VectorXd result(2);//输入方程并设置方程个数n
    //result(0) = -15*pow(x(0),8)*pow(x(1),7)-67*pow(x(0),5)*pow(x(1),10)-62*x(0)*pow(x(1),14)-45*pow(x(0),3)*pow(x(1),11)+58*pow(x(0),12)-56*pow(x(0),8)*pow(x(1),4)-47*pow(x(0),9)*pow(x(1),2)-59*pow(x(0),6)*pow(x(1),4)-37*pow(x(0),7)*pow(x(1),2)+87*pow(x(0),5)+11*pow(x(0),4)*x(1)-11*pow(x(0),2)*pow(x(1),3)+88*x(0)*pow(x(1),4)+52*pow(x(0),4)+44*pow(x(0),3)*x(1)+pow(x(0),2)*pow(x(1),2)-16*x(0)*pow(x(1),3)-55*pow(x(0),3)-34*pow(x(0),2)*x(1)-76*pow(x(0),2)-22*pow(x(1),2)-36*x(0);
    //result(1) = -43*pow(x(0),15)+77*pow(x(0),14)-46*pow(x(0),10)*pow(x(1),4)+63*pow(x(0),9)*pow(x(1),5)+27*pow(x(0),2)*pow(x(1),12)+84*pow(x(0),3)*pow(x(1),10)-83*pow(x(0),8)*x(1)-60*pow(x(1),6)+7*pow(x(0),4)*x(1)-11*pow(x(0),2)*pow(x(1),3)+2*x(0)*pow(x(1),4)-4*pow(x(1),5)+42*pow(x(0),2)*pow(x(1),2)+86*x(0)*pow(x(1),3)-99*pow(x(0),2)*x(1)+4*x(0)*pow(x(1),2)-164*pow(x(1),3)+45*x(0)*x(1)-38*x(1)+95;
    result(0) = 10 * pow(x(0), 16) * pow(x(1), 9) - 10 * pow(x(0), 8) * pow(x(1), 17) + 9 * pow(x(0), 15) * pow(x(1), 9) + 8 * pow(x(0), 5) * pow(x(1), 18) + \
     3 * pow(x(0), 20) * pow(x(1), 2) + 4 * pow(x(0), 9) * pow(x(1), 13) - 4 * pow(x(0), 3) * pow(x(1), 19) + pow(x(0), 16) * pow(x(1), 4) + \
     pow(x(0), 15) * pow(x(1), 5) - 2 * pow(x(0), 17) * pow(x(1), 2) - 8 * pow(x(0), 15) * pow(x(1), 4) + 7 * pow(x(0), 13) * pow(x(1), 5) + \
     4 * pow(x(0), 8) * pow(x(1), 10) + 8 * pow(x(0), 15) * pow(x(1), 2) + 7 * pow(x(0), 10) * pow(x(1), 7) - 10 * pow(x(0), 3) * pow(x(1), 14) - \
     7 * pow(x(0), 3) * pow(x(1), 12) - 2 * pow(x(0), 7) * pow(x(1), 7) + 7 * pow(x(0), 3) * pow(x(1), 10) - 10 * pow(x(0), 9) * pow(x(1), 3) - \
     2 * pow(x(0), 3) * pow(x(1), 7) + pow(x(0), 2) - 8 * pow(x(0), 2) * pow(x(1), 2) - 7 * pow(x(1), 2) - 1;
result(1) = -2 * pow(x(0), 24) * x(1) + 9 * pow(x(0), 20) * pow(x(1), 5) - pow(x(0), 24) - 8 * pow(x(0), 23) * x(1) - \
     pow(x(0), 10) * pow(x(1), 14) + 7 * pow(x(0), 22) * x(1) - 5 * pow(x(0), 19) * pow(x(1), 4) + 3 * pow(x(0), 22)  - \
     3 * pow(x(0), 13) * pow(x(1), 7) + 9 * pow(x(0), 2) * pow(x(1), 18) + 2 * pow(x(0), 10) * pow(x(1), 9) + 7 * pow(x(0), 7) * pow(x(1), 12) + \
     pow(x(0), 3) * pow(x(1), 16) - 10 * pow(x(0), 15) * pow(x(1), 3) - 4 * pow(x(0), 12) * pow(x(1), 6) - \
     10 * pow(x(0), 6) * pow(x(1), 12) - 8 * pow(x(0), 2) * pow(x(1), 14) + 4 * x(0) * pow(x(1), 14) - 9 * pow(x(0), 8) * pow(x(1), 4) + \
     10 * pow(x(0), 2) * pow(x(1), 9) - 6*pow(x(0),9)*x(1) - 4*pow(x(0),3)*pow(x(1),6) + 7 * pow(x(0), 7) + x(0)*pow(x(1), 6);
    return result; 
}

// 计算雅可比矩阵的零空间（用 QR 分解求解零空间）
MatrixXd nullspace(const MatrixXd& matrix) {
    FullPivLU<MatrixXd> lu(matrix);
    return lu.kernel();
}

// 计算方程组F(x)的雅可比矩阵
MatrixXd computeJacobian(const VectorXd& x) {
    int numEquations = F(x).size();
    int numVariables = x.size();
    MatrixXd jacobianMatrix(numEquations, numVariables);
    for (int i = 0; i < numEquations; ++i) {
        for (int j = 0; j < numVariables; ++j) {
            // 使用数值微分来计算雅可比矩阵的元素
            double h = 1e-6;
            VectorXd xPlusH = x;
            xPlusH(j) += h;
            jacobianMatrix(i, j) = (F(xPlusH)(i) - F(x)(i)) / h;
        }
    }
    return jacobianMatrix;
}

// 牛顿迭代求最终解
VectorXd finalnewtonIteration(const VectorXd& initialGuess, int maxIterations = 1000, double tolerance = 1e-6) {
    VectorXd x = initialGuess;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        VectorXd delta = -computeJacobian(x).fullPivLu().solve(F(x));
        x += delta;
        // 如果变化小于容差，认为已经收敛
        if (delta.norm() < tolerance && F(x).norm()<tolerance) {
            //cout << "FinalNewtonIteration Converged in " << iteration + 1 << " iterations." << endl;
            break;
        }
        // // 输出调试信息
        // cout << "Iteration: " << iteration + 1 << endl;
        // cout << "x: " << x.transpose() << endl;
        // cout << "Delta: " << delta.transpose() << endl;
        // cout << "Norm of F: " << F(x).norm() << endl;
        // cout << "F(x): " << F(x).transpose() << endl;
        // cout << endl;
    }
    return x;
}

//构建切平面与剩余方程组成的方程组
VectorXd f(const VectorXd& x, const VectorXd& tangentDirection, const VectorXd& initialGuess) {
    VectorXd result(2);
    result(0) = tangentDirection(0) * x(0) + tangentDirection(1) * x(1) -  tangentDirection.dot(initialGuess);//构建切平面
    //设置左乘参数
    double a=1;
    double b=3;
    //result(1) = (-15*pow(x(0),8)*pow(x(1),7)-67*pow(x(0),5)*pow(x(1),10)-62*x(0)*pow(x(1),14)-45*pow(x(0),3)*pow(x(1),11)+58*pow(x(0),12)-56*pow(x(0),8)*pow(x(1),4)-47*pow(x(0),9)*pow(x(1),2)-59*pow(x(0),6)*pow(x(1),4)-37*pow(x(0),7)*pow(x(1),2)+87*pow(x(0),5)+11*pow(x(0),4)*x(1)-11*pow(x(0),2)*pow(x(1),3)+88*x(0)*pow(x(1),4)+52*pow(x(0),4)+44*pow(x(0),3)*x(1)+pow(x(0),2)*pow(x(1),2)-16*x(0)*pow(x(1),3)-55*pow(x(0),3)-34*pow(x(0),2)*x(1)-76*pow(x(0),2)-22*pow(x(1),2)-36*x(0))*a     +        (-43*pow(x(0),15)+77*pow(x(0),14)-46*pow(x(0),10)*pow(x(1),4)+63*pow(x(0),9)*pow(x(1),5)+27*pow(x(0),2)*pow(x(1),12)+84*pow(x(0),3)*pow(x(1),10)-83*pow(x(0),8)*x(1)-60*pow(x(1),6)+7*pow(x(0),4)*x(1)-11*pow(x(0),2)*pow(x(1),3)+2*x(0)*pow(x(1),4)-4*pow(x(1),5)+42*pow(x(0),2)*pow(x(1),2)+86*x(0)*pow(x(1),3)-99*pow(x(0),2)*x(1)+4*x(0)*pow(x(1),2)-164*pow(x(1),3)+45*x(0)*x(1)-38*x(1)+95)*b;
    result(1) = (10 * pow(x(0), 16) * pow(x(1), 9) - 10 * pow(x(0), 8) * pow(x(1), 17) + 9 * pow(x(0), 15) * pow(x(1), 9) + 8 * pow(x(0), 5) * pow(x(1), 18) + \
     3 * pow(x(0), 20) * pow(x(1), 2) + 4 * pow(x(0), 9) * pow(x(1), 13) - 4 * pow(x(0), 3) * pow(x(1), 19) + pow(x(0), 16) * pow(x(1), 4) + \
     pow(x(0), 15) * pow(x(1), 5) - 2 * pow(x(0), 17) * pow(x(1), 2) - 8 * pow(x(0), 15) * pow(x(1), 4) + 7 * pow(x(0), 13) * pow(x(1), 5) + \
     4 * pow(x(0), 8) * pow(x(1), 10) + 8 * pow(x(0), 15) * pow(x(1), 2) + 7 * pow(x(0), 10) * pow(x(1), 7) - 10 * pow(x(0), 3) * pow(x(1), 14) - \
     7 * pow(x(0), 3) * pow(x(1), 12) - 2 * pow(x(0), 7) * pow(x(1), 7) + 7 * pow(x(0), 3) * pow(x(1), 10) - 10 * pow(x(0), 9) * pow(x(1), 3) - \
     2 * pow(x(0), 3) * pow(x(1), 7) + pow(x(0), 2) - 8 * pow(x(0), 2) * pow(x(1), 2) - 7 * pow(x(1), 2) - 1)*a + (-2 * pow(x(0), 24) * x(1) + 9 * pow(x(0), 20) * pow(x(1), 5) - pow(x(0), 24) - 8 * pow(x(0), 23) * x(1) - \
     pow(x(0), 10) * pow(x(1), 14) + 7 * pow(x(0), 22) * x(1) - 5 * pow(x(0), 19) * pow(x(1), 4) + 3 * pow(x(0), 22)  - \
     3 * pow(x(0), 13) * pow(x(1), 7) + 9 * pow(x(0), 2) * pow(x(1), 18) + 2 * pow(x(0), 10) * pow(x(1), 9) + 7 * pow(x(0), 7) * pow(x(1), 12) + \
     pow(x(0), 3) * pow(x(1), 16) - 10 * pow(x(0), 15) * pow(x(1), 3) - 4 * pow(x(0), 12) * pow(x(1), 6) - \
     10 * pow(x(0), 6) * pow(x(1), 12) - 8 * pow(x(0), 2) * pow(x(1), 14) + 4 * x(0) * pow(x(1), 14) - 9 * pow(x(0), 8) * pow(x(1), 4) + \
     10 * pow(x(0), 2) * pow(x(1), 9) - 6*pow(x(0),9)*x(1) - 4*pow(x(0),3)*pow(x(1),6) + 7 * pow(x(0), 7) + x(0)*pow(x(1), 6))*b;
    return result;
}
    
// 计算方程组f(x)的雅可比矩阵
MatrixXd newJacobian(const VectorXd& x, const std::function<VectorXd(const VectorXd&)>& f) {
    int numEquations = x.size();
    int numVariables = x.size();
    MatrixXd jacobianMatrix(numEquations, numVariables);
    for (int i = 0; i < numEquations; ++i) {
        for (int j = 0; j < numVariables; ++j) {
            // 使用数值微分来计算雅可比矩阵的元素
            double h = 1e-6;
            VectorXd xPlusH = x;
            xPlusH(j) += h;
            jacobianMatrix(i, j) = (f(xPlusH)(i) - f(x)(i)) / h;
        }
    }
    return jacobianMatrix;
}

// 牛顿迭代函数
VectorXd newtonIteration(const VectorXd& point, const VectorXd& tangentDirection, int maxIterations = 100, double tolerance = 1e-6) {
    VectorXd x = point;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        VectorXd delta = -newJacobian(x, std::function<VectorXd(const VectorXd&)>([&](const VectorXd& input) { return f(input, tangentDirection, point); })).fullPivLu().solve(f(x, tangentDirection, point));
        // 更新切平面上的点
        x += delta;
        // 如果变化小于容差，认为已经收敛
        if (delta.norm() < tolerance) {
            //cout << "NewtonMethod Converged in " << iteration + 1 << " iterations." << endl;
            break;
        }
    }
    return x;
}

    bool pointExists(MatrixXd points, VectorXd Solution, int n) 
    {
        for (int i = 0; i < n; ++i) {
            if ((Solution-points.col(i)).norm()<1e-6) {
                return true; // 点已存在，立即返回 true
            }
        }
        return false; // 遍历完所有点后，点不存在
    } 

// 多步追踪
VectorXd multiStepTracking(const VectorXd& initialGuess, int numEquations, int numVariables, int numSteps, double stepSize) {
    VectorXd currentPoint = initialGuess;
    VectorXd Point;
    int n=1;     MatrixXd points(2,200); points.col(0)=initialGuess;
    for (int step = 0; step < numSteps; ++step) {
        MatrixXd JacobianMatrix = computeJacobian(currentPoint);
        MatrixXd extractJacobian = JacobianMatrix.topRows(numEquations - 1);
        // 计算雅可比矩阵的零空间，即切线方向
        MatrixXd tangentDirection = -nullspace(extractJacobian);
        cout<<"切向量为："<<tangentDirection<<endl;
        // 沿切线方向移动一个步长
        currentPoint += stepSize * tangentDirection;
        // 构建超平面（超平面由选定的n-1个方程在新点的法向量构成）
        JacobianMatrix = computeJacobian(currentPoint);
        // 利用牛顿迭代在超平面上找到与曲线的新交点
        VectorXd intersectionPoint = newtonIteration(currentPoint, tangentDirection);
        // 输出当前交点
        //cout << "第" << step + 1 <<"步得到新交点为: (" << intersectionPoint(0) << ", " << intersectionPoint(1) << ")" << endl;
        // 验证新的点是否满足剩余方程，如果满足阈值则停止追踪，转而牛顿迭代求得精确解
        VectorXd residual = F(intersectionPoint);
        //cout<<"在该点处（剩余）方程残差为："<<residual.norm()<<endl;
        Point = intersectionPoint;
        if (residual.norm() < 100 && (intersectionPoint - initialGuess).norm() > 0.5) {             
            //cout << "在第" << step + 1 <<"步追踪时附近可能有解"<<endl; 
            currentPoint = intersectionPoint;
            VectorXd Solution = finalnewtonIteration(currentPoint);   
            if(pointExists(points, Solution, n)==0)
            { 
                cout << "在第" << step + 1 <<"步追踪时附近有新解"<<endl; 
                points(0,n)=Solution(0); points(1,n)=Solution(1);
                n++;
            }
            //输出解点
            //cout << "最终得到的解点为: (" << Solution(0) << ", " << Solution(1) <<")" << endl;
            //cout << "解点处每个方程的值："<<F(Solution)(0)<<", "<<F(Solution)(1)<<endl;//验证解点正确性
            //cout <<" "<<endl;
        }
    }
    for(int i=0;i<n;i++)
    {
        cout<<points(0,i)<<" "<<points(1,i)<<endl;
    }
    return Point;
}

int main() {
    // 初始解点
    VectorXd initialGuess(2);
    //initialGuess << 1.0365, 0.6903;
    initialGuess << -0.8646,1.1365;
    // 多步追踪法参数
    int numEquations = 2;
    int numVariables = 2;
    int numSteps = 200;
    //double stepSize = 0.01;示例方程可能出现全部解的参数；
    double stepSize = 0.05;
    // 调用多步追踪法
    multiStepTracking(initialGuess, numEquations, numVariables, numSteps, stepSize);
    return 0;
}