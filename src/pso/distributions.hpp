/**
 * @file distributions.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Random numbers from other distributions, calculated from uniform ones.
 *
 * Only depends on the standard library, so every optimizer can use it.
 *
 * Normal distribution: get_standard_normal maps one uniform random number to one normal random
 * number, with the inverse of the normal distribution function. Common alternatives (Box-Muller,
 * ziggurat) use two uniform numbers or a varying amount of them. With exactly one, a normal number
 * has a fixed position in the run's random stream like every other number, see wyrand.hpp.
 *
 * The inverse is algorithm AS 241 (PPND16) of M. J. Wichura, "The Percentage Points of the Normal
 * Distribution", Applied Statistics 37(3), 1988, pp. 477-484. Its relative error is about 1e-16.
 *
 * @version 0.1
 * @date 2026-12-31
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <cmath>
#include <limits>

/**
 * @brief The value that a standard normal random number (mean 0, standard deviation 1) stays below
 * with the given probability.
 *
 * With a probability that is uniform on [0, 1), the result is a standard normal random number.
 *
 * The calculation is a ratio of two polynomials, with different coefficients in the centre (85 % of
 * all numbers), in the tails, and in the far tails. The order of the operations affects rounding.
 * The tests compare every bit with Python's statistics.NormalDist, which has the same order, so
 * keep it.
 *
 * @param probability In [0, 1).
 * @return The value, or -infinity for a probability of 0.
 */
inline double get_standard_normal(double probability){
    const double q {probability - 0.5};

    //Centre: probabilities from 0.075 to 0.925.
    if(std::fabs(q) <= 0.425){
        const double r {0.180625 - q * q};
        const double numerator {
            (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r
                  + 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r
                + 1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r
              + 1.3314166789178437745e+2) * r + 3.3871328727963666080e+0) * q
        };
        const double denominator {
            (((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r
                  + 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r
                + 5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r
              + 4.2313330701600911252e+1) * r + 1.0)
        };
        return numerator / denominator;
    }

    //Tails: work with the distance to the nearer end, 0 or 1.
    const double tail {q <= 0.0 ? probability : 1.0 - probability};
    if(tail <= 0.0){
        return -std::numeric_limits<double>::infinity();
    }
    double r {std::sqrt(-std::log(tail))};
    double numerator, denominator;
    if(r <= 5.0){
        r = r - 1.6;
        numerator =
            (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r
                  + 2.41780725177450611770e-1) * r + 1.27045825245236838258e+0) * r
                + 3.64784832476320460504e+0) * r + 5.76949722146069140550e+0) * r
              + 4.63033784615654529590e+0) * r + 1.42343711074968357734e+0);
        denominator =
            (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r
                  + 1.51986665636164571966e-2) * r + 1.48103976427480074590e-1) * r
                + 6.89767334985100004550e-1) * r + 1.67638483018380384940e+0) * r
              + 2.05319162663775882187e+0) * r + 1.0);
    }
    else{
        r = r - 5.0;
        numerator =
            (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r
                  + 1.24266094738807843860e-3) * r + 2.65321895265761230930e-2) * r
                + 2.96560571828504891230e-1) * r + 1.78482653991729133580e+0) * r
              + 5.46378491116411436990e+0) * r + 6.65790464350110377720e+0);
        denominator =
            (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r
                  + 1.84631831751005468180e-5) * r + 7.86869131145613259100e-4) * r
                + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r
              + 5.99832206555887937690e-1) * r + 1.0);
    }
    const double value {numerator / denominator};
    return q < 0.0 ? -value : value;
}
