/**
 * @file method_settings.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Settings of the methods that can be exchanged in the optimizer, such as the inertia weight
 * and learning methods: find a method by its name, check its parameters and fill in the defaults.
 *
 * Every kind of method (inertia, learning) has its own types and two tables:
 *
 *      Settings     What the user gives: a method, and optional parameters.
 *      Parameters   The same with all defaults filled in, as used during a run.
 *      Info         Name and parameters of one method, and what else the optimizer has to know.
 *
 *      METHODS      One Info per method, in the order of the enum of the methods.
 *      FIELDS       One ParameterField per parameter, see there.
 *
 * The functions here only use these tables. They refer to a parameter by its name, so that all
 * parameters can be handled in one loop. Limits of the values are checked separately for each kind.
 *
 * @version 0.1
 * @date 2027-01-01
 *
 * @copyright Copyright (c) 2027
 *
 */

#pragma once
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

/**
 * @brief Condition for a parameter to have an effect: the state of a switch of the same method.
 */
struct NeededSwitch {
    std::string name {};  //Name of the switch. Empty: no condition.
    bool state {true};    //Whether the switch must be on or off.
};

/**
 * @brief A parameter of a method.
 */
struct MethodParameter {
    std::string name;
    double default_value;     //Infinity stands for "no limit".
    NeededSwitch needs {};    //Setting the parameter without this condition is an error.
    bool is_switch {false};   //Whether the parameter is true (1) or false (0).
};

/**
 * @brief Connects the name of a parameter with its members in the settings given by the user and in
 * the resolved parameters.
 */
template <typename Settings, typename Parameters>
struct ParameterField {
    const char* name;
    std::optional<double> Settings::* given;
    double Parameters::* resolved;
};


namespace method_settings {

/**
 * @brief Find a method by its name.
 *
 * @param kind Kind of the methods for the error message, e.g. "inertia".
 * @throws std::invalid_argument if there is no method with this name.
 */
template <typename Info>
const Info& find_method(
    const std::string& kind,
    const std::vector<Info>& methods,
    const std::string& name
){
    std::string names;
    for(const Info& info : methods){
        if(info.name == name){
            return info;
        }
        names += (names.empty() ? "" : ", ") + info.name;
    }
    throw std::invalid_argument(
        "Unknown " + kind + " method '" + name + "'. The methods are: " + names
    );
}

/**
 * @brief Find a parameter of a method by its name.
 *
 * @return nullptr if the method does not use this parameter.
 */
inline const MethodParameter* find_parameter(
    const std::vector<MethodParameter>& parameters,
    std::string_view name
){
    for(const MethodParameter& parameter : parameters){
        if(parameter.name == name){
            return &parameter;
        }
    }
    return nullptr;
}

/**
 * @brief Value of a parameter: the one given by the user, or the default.
 */
template <typename Settings, typename Parameters>
double get_value(
    const MethodParameter& parameter,
    const std::vector<ParameterField<Settings, Parameters>>& fields,
    const Settings& settings
){
    for(const auto& field : fields){
        if(parameter.name == field.name){
            return (settings.*field.given).value_or(parameter.default_value);
        }
    }
    throw std::logic_error("Parameter " + parameter.name + " is missing in FIELDS!");
}

/**
 * @brief Whether a parameter has an effect with the switches of these settings.
 */
template <typename Info, typename Settings, typename Parameters>
bool is_used(
    const MethodParameter& parameter,
    const Info& info,
    const std::vector<ParameterField<Settings, Parameters>>& fields,
    const Settings& settings
){
    if(parameter.needs.name.empty()){
        return true;
    }
    const MethodParameter* needed {find_parameter(info.parameters, parameter.needs.name)};
    if(!needed){
        throw std::logic_error("Switch " + parameter.needs.name + " is missing in METHODS!");
    }
    const bool is_on {get_value(*needed, fields, settings) != 0.0};
    return is_on == parameter.needs.state;
}

/**
 * @brief Check which parameters the user has set, and fill in the defaults of the others.
 *
 * @param kind Kind of the method for the error messages, e.g. "inertia".
 * @param info The chosen method.
 * @return All parameters. Those that have no effect are 0.
 * @throws std::invalid_argument if a given parameter has no effect, is not finite, or is a switch
 * that is neither 0 nor 1.
 */
template <typename Info, typename Settings, typename Parameters>
Parameters resolve_parameters(
    const std::string& kind,
    const Info& info,
    const std::vector<ParameterField<Settings, Parameters>>& fields,
    const Settings& settings
){
    Parameters parameters;
    parameters.method = settings.method;
    for(const auto& field : fields){
        const std::optional<double>& given {settings.*field.given};
        const std::string label {"The " + kind + " parameter " + field.name};
        const MethodParameter* parameter {find_parameter(info.parameters, field.name)};
        if(!parameter){
            if(!given){
                continue;
            }
            std::string names;
            for(const MethodParameter& used : info.parameters){
                names += (names.empty() ? "" : ", ") + used.name;
            }
            throw std::invalid_argument(
                "The " + kind + " method '" + info.name + "' takes "
                + (names.empty() ? "no parameters" : names) + ", got " + field.name
            );
        }
        if(!is_used(*parameter, info, fields, settings)){
            if(!given){
                continue;
            }
            const std::string state {parameter->needs.state ? "off" : "on"};
            throw std::invalid_argument(
                label + " has no effect with " + parameter->needs.name + "=" + state + "!"
            );
        }
        if(given && !std::isfinite(*given)){
            throw std::invalid_argument(label + " must be a finite number!");
        }
        const double value {given.value_or(parameter->default_value)};
        if(parameter->is_switch && value != 0.0 && value != 1.0){
            throw std::invalid_argument(label + " must be true or false!");
        }
        parameters.*field.resolved = value;
    }
    return parameters;
}

/**
 * @brief A method with the parameters that have an effect, as text for console output, e.g.
 * "linear(w_start=0.9, w_end=0.4)". Without parameters only the name, e.g. "standard".
 */
template <typename Info, typename Settings, typename Parameters>
std::string describe_settings(
    const Info& info,
    const std::vector<ParameterField<Settings, Parameters>>& fields,
    const Settings& settings
){
    std::ostringstream out;
    out << info.name;
    std::string separator {"("};
    for(const MethodParameter& parameter : info.parameters){
        if(!is_used(parameter, info, fields, settings)){
            continue;
        }
        const double value {get_value(parameter, fields, settings)};
        out << separator << parameter.name << "=";
        if(parameter.is_switch){
            out << (value != 0.0 ? "on" : "off");
        }
        else if(value == std::numeric_limits<double>::infinity()){
            out << "off";  //No limit.
        }
        else{
            out << value;
        }
        separator = ", ";
    }
    if(!info.parameters.empty()){
        out << ")";
    }
    return out.str();
}

} //namespace method_settings
