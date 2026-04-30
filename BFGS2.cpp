#include <iostream>
#include <cmath>
#include <vector>
#include <numeric>

std::vector<double> F(const std::vector<double>& x) {
    std::vector<double> result(3);//输入方程并设置方程个数n
    result[0] = 6*pow(x[0], 15) - 6*pow(x[0], 4)*pow(x[1], 4)*pow(x[2], 7) - 4*pow(x[0], 7)*pow(x[1], 4)*pow(x[2], 3) - 9*pow(x[0], 2)*pow(x[1], 11)*x[2] + pow(x[0], 2)*pow(x[1], 9)*pow(x[2], 3) - 8*pow(x[0], 2)*pow(x[1], 10)*x[2] + 6*x[0]*pow(x[1], 11)*x[2] + 6*pow(x[0], 4)*x[1]*pow(x[2], 6) - 7*pow(x[0], 5)*x[1] + 9*pow(x[0], 2)*pow(x[1], 4);
    result[1] = 3*pow(x[0], 2)*pow(x[1], 2)*pow(x[2], 11) - 8*pow(x[0], 8)*pow(x[1], 3)*pow(x[2], 3) - 2*x[0]*pow(x[1], 3)*pow(x[2], 10) - 6*x[0]*pow(x[1], 2)*pow(x[2], 11) - 9*pow(x[0], 5)*pow(x[1], 6)*pow(x[2], 2) - 6*pow(x[0], 5)*pow(x[1], 3)*pow(x[2], 5) - 8*pow(x[1], 5)*pow(x[2], 3) - 2*pow(x[0], 5)*pow(x[2], 2) + 10*pow(x[0], 2)*pow(x[1], 5) - 9*pow(x[2], 4);
    result[2] = pow(x[0], 5)*x[1]*pow(x[2], 9) + 2*pow(x[0], 13)*x[2] - 2*pow(x[0], 3)*pow(x[1], 6)*pow(x[2], 3) + 9*x[0]*pow(x[1], 6)*pow(x[2], 5) + 3*pow(x[1], 4)*pow(x[2], 8) - 2*x[0]*pow(x[1], 2)*pow(x[2], 8) + 8*pow(x[0], 2)*pow(x[1], 4)*pow(x[2], 3) - 10*x[0]*x[1]*pow(x[2], 3) - 10*x[0]*pow(x[2], 2);
    return result;
}

std::vector<double> aimfunction(const std::vector<double>& x) {
    std::vector<double> result(1);
    int numEquations = F(x).size();//方程个数
    for (int i = 0; i < numEquations; i++) {//构造目标函数为所有方程的平方和
        result[0] += F(x)[i] *  F(x)[i];
    }
	return result; 
}
std::vector<double> lineSearch(const std::vector<double>& x, const std::vector<double>& f, const std::vector<double>& gradient, const std::vector<double>& p) {
    	double alpha = 1.0; // 初始步长
    	double c = 0.1; // Armijo条件系数
    	double rho = 0.5; // 步长缩减比例
	    while (true) {
	        std::vector<double> newX(x.size());
	        for (size_t i = 0; i < x.size(); ++i) {
	            newX[i] = x[i] + alpha * p[i];
	        }
	        std::vector<double> newF = F(newX);
	        double condition = c * alpha * std::inner_product(gradient.begin(), gradient.end(), p.begin(), 0.0);//由于alpha初始为1，故乘alpha等同于每次search时累乘一个rho
	        double decrease = 0.0;
	        decrease = aimfunction(newX)[0] - aimfunction(x)[0];
	        if (decrease <= condition) {
				return newX;
	        }
	        alpha *= rho; // 缩减步长
	    }
}

std::vector<double> bfgsMethod(const std::vector<double>& initialGuess, int maxIterations, double tolerance) {
    std::vector<double> x = initialGuess;
    int numVariables = initialGuess.size();//变量个数
    int numEquations = F(initialGuess).size();//方程个数
    std::vector<std::vector<double>> B(numVariables, std::vector<double>(numVariables)); // Hessian approximation
    for (int i = 0; i < numVariables; i++) {
        B[i][i] = 1.0; // Initialize Hessian approximation as identity matrix
    }
    int iteration = 0;
    do {
        std::vector<double> f = F(x);
        double normF = 0.0; // Reset normF for each iteration
        for (double val : f) {
            normF += std::abs(val * val);
        }
        normF = std::sqrt(normF);
        std::vector<double> p(numVariables, 0.0); // 初始化负梯度向量p 
        std::vector<double> gradient(numVariables, 0.0);
		double h = 1e-6; double fPlusH=0.0;double fMinusH=0.0;// 差商步长
		for (int i = 0; i < numVariables; i++) {//计算出f的梯度向量gradient，并将负梯度赋给p
                std::vector<double> xPlusH = x;
                std::vector<double> xMinusH = x;
                xPlusH[i] += h;
                xMinusH[i] -= h;
                for (int j = 0; j < numEquations; j++){
                	fPlusH += F(xPlusH)[j] * F(xPlusH)[j];
                	fMinusH += F(xMinusH)[j] * F(xMinusH)[j];
            	}
                gradient[i] =  (fPlusH - fMinusH) / (2 * h);
                p[i] = -(fPlusH - fMinusH) / (2 * h);
        }
		std::vector<double> newX = lineSearch(x, aimfunction(x), gradient, p); // 使用线搜索确定步长并得到新的位置
        x = newX; // 更新位置
        std::vector<double> fNew = F(x);
        std::vector<double> y(numVariables,0.0);
        for (int i = 0; i < numVariables; i++) {
            y[i] = fNew[i] - f[i];
        }
        std::vector<std::vector<double>> BNew(numVariables, std::vector<double>(numVariables));//存储更新后的近似 Hessian 矩阵
        double yDoty = 0.0;
        double yDotBBy = 0.0;
        double yDotp = 0.0;
        double pDotBBp = 0.0;
        std::vector<double> BDotp(numVariables,0.0);
        for (int i = 0; i < numVariables; i++) {
            yDoty += y[i] * y[i];
            yDotp += y[i] * p[i];
            for (int j = 0; j < numVariables; j++) {
                yDotBBy += y[i] * B[i][j] * y[j];
                pDotBBp += p[i] * B[i][j] * p[j];
                BDotp[i] += B[i][j]*p[j];
            }
        }
        double scaleFactor = yDoty / yDotBBy;
        for (int i = 0; i < numVariables; i++) {
			for (int j = 0; j < numVariables; j++){  
                BNew[i][j] = B[i][j] + (y[i]*y[j])/yDotp;
                BNew[i][j] = BNew[i][j] - (BDotp[i] * BDotp[j])/pDotBBp;
                }
            }
        B = BNew;
        iteration++;
     
    //Add debugging output
    std::cout << "Iteration: " << iteration << std::endl;
    std::cout << "x: ";
    for (double val : x) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    std::cout << "f: ";
    for (double val : f) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    std::cout << "normF: " << normF << std::endl;
    std::cout << "p: ";
    for (double val : p) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    std::cout << "B: " << std::endl;
    for (int i = 0; i < numVariables; i++) {
        for (int j = 0; j < numVariables; j++) {
            std::cout << B[i][j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    if (normF < tolerance)
        break;
    } while (iteration < maxIterations);

    return x;
}

int main() {
    int numVariables = 3;
    std::vector<double> initialGuess = {-0.498181, 0.0127628,3.94723};//设置初始解点
    int maxIterations =1000;
    double tolerance = 1e-6;
    std::vector<double> solution = bfgsMethod(initialGuess, maxIterations, tolerance);
    std::cout << "Solution: ";
    for (double val : solution) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    std::cout<<F(solution)[0]<<" "<<F(solution)[1]<<std::endl;
    return 0;
}
