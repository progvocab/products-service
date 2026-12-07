There is no universally fixed list of empirical models that are not ML. However, there is a large family of traditional empirical and statistical modelling techniques that can be constructed without using modern ML algorithms.

Below is a practical catalogue, particularly relevant to business modelling, engineering, forecasting and prediction.

### 1\. Curve fitting and mathematical models

These techniques identify a mathematical relationship between input and output variables using observed data.

| Model                  | How it works                                                        | Common use case                                          |
| ---------------------- | ------------------------------------------------------------------- | -------------------------------------------------------- |
| Linear model           | Fits a straight-line equation to observed data.                     | Predicting sales based on advertising spend.             |
| Polynomial model       | Fits a polynomial equation to capture curved relationships.         | Predicting equipment performance as temperature changes. |
| Exponential model      | Models growth or decay using an exponential function.               | Population growth, battery degradation.                  |
| Logarithmic model      | Models relationships where growth slows as input increases.         | Learning curves, diminishing returns.                    |
| Power-law model        | Fits a relationship of the form .                                   | Estimating network traffic or scaling costs.             |
| Piecewise linear model | Uses different linear equations for different input ranges.         | Electricity pricing based on consumption slabs.          |
| Saturation model       | Models growth that approaches a maximum limit.                      | Market penetration and product adoption.                 |
| Sigmoid curve model    | Uses an S-shaped curve to represent gradual adoption or transition. | Technology adoption and customer conversion.             |

### 2\. Interpolation and approximation models

These estimate unknown values using existing observations.

| Model                           | How it works                                                      | Common use case                                  |
| ------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------ |
| Linear interpolation            | Estimates a value along a straight line between two known points. | Estimating temperature between sensor readings.  |
| Polynomial interpolation        | Constructs a polynomial passing through known observations.       | Scientific measurement approximation.            |
| Spline interpolation            | Connects observations using multiple smooth polynomial segments.  | Image resizing and engineering measurements.     |
| Nearest-neighbour interpolation | Uses the closest observed data point.                             | Filling missing sensor readings.                 |
| Extrapolation                   | Extends an observed mathematical relationship beyond known data.  | Estimating future demand from historical trends. |

### 3\. Statistical and averaging models

These use statistical properties of historical observations to describe or predict behaviour.

| Model                   | How it works                                                    | Common use case                         |
| ----------------------- | --------------------------------------------------------------- | --------------------------------------- |
| Moving average          | Averages the most recent observations.                          | Daily sales forecasting.                |
| Weighted moving average | Assigns different weights to historical observations.           | Giving recent sales more importance.    |
| Exponential smoothing   | Gives progressively less weight to older observations.          | Inventory demand forecasting.           |
| Simple average model    | Uses the historical mean as the prediction.                     | Baseline demand estimation.             |
| Median model            | Uses the historical median to reduce the influence of outliers. | Estimating typical transaction value.   |
| Seasonal average        | Calculates averages for recurring seasonal periods.             | Monthly electricity demand.             |
| Variance-based model    | Uses historical variance to estimate expected variability.      | Financial risk and process monitoring.  |
| Percentile model        | Uses historical percentiles to establish expected thresholds.   | API latency SLAs and capacity planning. |

### 4\. Time-series models

These specifically model observations collected over time.

| Model                | How it works                                                  | Common use case                               |
| -------------------- | ------------------------------------------------------------- | --------------------------------------------- |
| Trend model          | Estimates the long-term direction of a time series.           | Annual revenue forecasting.                   |
| Seasonal model       | Captures recurring patterns at fixed intervals.               | Retail demand during festivals.               |
| Holt's linear trend  | Combines level and trend estimates to forecast future values. | Monthly demand forecasting.                   |
| Holt-Winters         | Models level, trend and seasonality together.                 | Airline passenger forecasting.                |
| AR model             | Predicts current values using previous observations.          | Temperature and traffic forecasting.          |
| MA time-series model | Models observations using previous forecast errors.           | Economic and industrial time-series analysis. |
| ARMA                 | Combines autoregressive and moving-average components.        | Stationary time-series forecasting.           |
| ARIMA                | Combines autoregression, differencing and moving averages.    | Sales and demand forecasting.                 |
| SARIMA               | Extends ARIMA to handle seasonality.                          | Monthly product demand.                       |

### 5\. Rule-based and scoring models

These are especially relevant to your original RFM propensity-to-buy example.

| Model                     | How it works                                                        | Common use case                        |
| ------------------------- | ------------------------------------------------------------------- | -------------------------------------- |
| Weighted scoring          | Combines variables using manually selected weights.                 | Customer propensity scoring using RFM. |
| Threshold model           | Produces a decision when a variable crosses a specified threshold.  | Credit eligibility screening.          |
| Boundary-offset model     | Predicts an event using a known boundary plus an estimated offset.  | TV advertisement break prediction.     |
| Decision table            | Maps combinations of conditions to predefined outcomes.             | Insurance eligibility.                 |
| Rule-based classification | Applies predefined IF-THEN rules to classify observations.          | Fraud screening using known rules.     |
| Lookup-table model        | Retrieves an output from previously observed input-output mappings. | Pricing and product configuration.     |
| Ratio model               | Uses ratios between variables to estimate outcomes.                 | Revenue per customer forecasting.      |
| Scorecard model           | Assigns points to characteristics and combines them into a score.   | Traditional credit risk assessment.    |

### 6\. Engineering and system identification models

These are particularly important when modelling real-world systems using measurements.

| Model                            | How it works                                                                                     | Common use case                            |
| -------------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------ |
| First-order system model         | Models a system with one dominant response time constant.                                        | Temperature control systems.               |
| Second-order system model        | Models systems with two dynamic components, including damping and oscillation.                   | Mechanical vibration analysis.             |
| Transfer function model          | Represents input-output behaviour using a ratio of mathematical functions in the Laplace domain. | Motor and control-system modelling.        |
| State-space model                | Represents system behaviour through internal state variables and equations.                      | Aircraft and industrial control systems.   |
| Difference equation model        | Describes how a system changes from one discrete time step to another.                           | Digital signal processing.                 |
| Differential equation model      | Describes continuous changes using derivatives, with parameters estimated from observations.     | Chemical reaction and population dynamics. |
| Empirical response-surface model | Fits a mathematical surface to experimental inputs and outputs.                                  | Manufacturing process optimisation.        |

### 7\. Experimental and statistical models

| Model                         | How it works                                                                                  | Common use case                                   |
| ----------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Least-squares fitting         | Estimates parameters by minimising squared prediction errors.                                 | Calibrating sensor measurements.                  |
| Maximum likelihood estimation | Estimates parameters that make observed data most likely under an assumed distribution.       | Estimating reliability and failure rates.         |
| Bayesian statistical model    | Combines prior assumptions with observed data to estimate unknown quantities.                 | Reliability estimation with limited observations. |
| Design of experiments (DOE)   | Uses structured experiments to estimate the effects of input variables.                       | Optimising manufacturing processes.               |
| Analysis of variance (ANOVA)  | Compares group means to determine whether observed differences are statistically significant. | Comparing manufacturing processes.                |

### How I would organise your learning

Rather than studying these 40+ techniques independently, I would follow this progression:

* Descriptive statistics

    Mean, median, variance, standard deviation, distributions and percentiles.

* Mathematical modelling

    Linear, polynomial, exponential, logarithmic and piecewise models.

* Parameter estimation

    Least squares, maximum likelihood and curve fitting.

* Time-series modelling

    Moving averages, exponential smoothing, trend and seasonality, ARIMA.

* Business and engineering modelling

    Weighted scoring, thresholds, boundary-offset models and system identification.

* Model evaluation

    Residuals, MAE, RMSE, R-squared, validation and prediction error.

One important clarification: Some techniques in this list, particularly linear regression, logistic regression, ARIMA and neural networks, are also classified as machine learning in broader academic and industry definitions. The distinction isn't always about the mathematical algorithm; it is also about the modelling tradition and how the technique is used.

