#include <iostream>
#include <cmath>
#include <vector>
#include <numeric>

std::vector<double> F(const std::vector<double>& x) {
    std::vector<double> result(5);
	result[0]= 10 * pow(x[0], 5) * pow(x[2], 10) + 2 * pow(x[1], 2) * pow(x[2], 12) - 2 * pow(x[0], 3) * pow(x[1], 8) * pow(x[2], 2) - 4 * pow(x[0], 4) * pow(x[1], 1) * pow(x[2], 6) - 5 * pow(x[0], 3) * pow(x[1], 4) * pow(x[2], 4) - 4 * x[0] * pow(x[1], 4) * pow(x[2], 5) + 7 * pow(x[0], 8) * x[1] - 2 * pow(x[0], 6) * x[2] + 9 * pow(x[1], 3) * pow(x[2], 4);
    result[1]= -2 * pow(x[1], 6) * pow(x[2], 9) + 3 * pow(x[0], 8) * pow(x[1], 2) * pow(x[2], 4) - 10 * pow(x[0], 8) * pow(x[2], 6) + 3 * pow(x[0], 2) * pow(x[2], 12) + 5 * pow(x[1], 7) * pow(x[2], 7) + 6 * pow(x[0], 9) * pow(x[1], 2) * x[2] - 9 * pow(x[0], 3) * x[1] * pow(x[2], 7) + 10 * pow(x[0], 5) * pow(x[1], 2) * pow(x[2], 2) + 7 * pow(x[0], 4) * pow(x[2], 3);
    result[2]= 3 * pow(x[0], 8) * pow(x[1], 2) * pow(x[2], 5) + 10 * pow(x[0], 5) * pow(x[1], 10) + 6 * pow(x[0], 2) * pow(x[1], 9) * pow(x[2], 4) + 9 * pow(x[0], 12) * x[1] * x[2] - 3 * pow(x[0], 2) * pow(x[1], 8) * pow(x[2], 4) + 8 * pow(x[0], 4) * pow(x[1], 7) * pow(x[2], 2) + 2 * pow(x[0], 9) * pow(x[2], 2) - 3 * pow(x[0], 4) * pow(x[1], 4) + 8 * x[0] * pow(x[2], 3) - 4 * x[1] * x[2];
    return result; 
}

int main() {
    int numVariables = 3;
    std::vector<double> initialGuess = {0.7493431605284432, -1.0313393545600795, 1.1953618966766582};

    std::cout << std::endl;
    std::cout<<F(initialGuess)[0]<<" "<<F(initialGuess)[1]<<" "<<F(initialGuess)[2]<<std::endl;
    
    
    return 0;
}
