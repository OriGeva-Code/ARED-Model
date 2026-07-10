# Detailed Characterization and Scientific Research: ARED-Model

**Predicting Real Estate Prices in Argentina using Machine Learning and Advanced Data Analysis**

## 1. Target of Research

The real estate market in Argentina is characterized by high volatility, socio-economic disparities, and complex relationships between a property's features and its price. Traditional models assume a linear relationship between variables (e.g., assuming every additional square meter adds a fixed value), an assumption that rarely holds true in reality.

* **Research Question:** How can we accurately model and predict property prices in the Argentine real estate market by addressing non-linear variables, utilizing feature engineering, applying smart correlation filtering, and leveraging a decision tree-based model (Random Forest)?

## 2. Data Collection

The data for this research was sourced from the ARED (Argentina Real Estate Dataset), which contains thousands of listings for properties on the market. The raw data includes both structural information (number of rooms, built area, total area) and geographic information (coordinates).

## 3. Data Preprocessing

Raw real estate data contains significant "noise" and outliers. Handling these anomalies was executed in a calculated, targeted manner:

1. **Property Type Filtering:** We chose to focus exclusively on residential properties (houses and apartments) and mixed-use spaces (hybrid). **Non-residential properties were filtered out**, as predicting their value is not the objective of our project. Furthermore, the pricing model for such properties operates on entirely different economic logic (business yield/ROI), and including them would have introduced significant bias into our residential model.
2. **Targeted Outlier Detection via DBSCAN:** Instead of running the DBSCAN algorithm blindly across all features at once (n-dimensions), we performed outlier filtering on a per-feature basis against the target variable. Because we had a sufficiently large dataset, we could afford to drop anomalous samples per specific feature. Importantly, this removal was not done blindly: we separated the analysis by property type (houses separately from apartments) to ensure that an outlier for an apartment was not measured against the standards of a private house.
3. **Robust Normalization (For DBSCAN Only):** Since property features (especially for apartments) exhibit significantly skewed distributions, we applied Robust Normalization. This method relies on the median and the Interquartile Range (IQR), making it resistant to the extreme outliers that had not yet been filtered. **Crucially**, this normalization was performed *solely* to run the DBSCAN algorithm (which is distance-based and therefore highly sensitive to varying data scales). Once DBSCAN completed its task and outliers were removed, the normalization was reversed. The subsequent Exploratory Data Analysis (EDA) and model training (Random Forest, which is scale-invariant) were conducted on the cleaned data in its original scale.

## 4. Feature Engineering & Selection

1. **Creating New Structural Features:** We engineered new variables that reflect buyer psychology and spatial utility—namely, **Land Ratio** (built area divided by total plot area) and **Area per Room**.
2. **K-Means Zoning:** We utilized the K-Means algorithm to cluster geographic coordinates into distinct Zones. This step was particularly effective in dealing with properties located in provinces categorized vaguely as "Other"—the generated Zones helped the model pinpoint the actual localized context of these properties.
3. **Why Spearman and not Pearson Correlation?** Pearson's correlation coefficient only measures strict *linear* relationships. In real estate, relationships are generally non-linear but exhibit a monotonic trend (e.g., the impact of apartment size on price changes at the extremes). The Spearman rank-order correlation evaluates the *monotonic relationship* between ranked variables. Therefore, it is the most mathematically appropriate tool for identifying redundancies and multicollinearity in our specific dataset.

## 5. Algorithms and Model Architecture

The chosen model for prediction is the **Random Forest Regressor**. Working with this model involved critical technical adjustments:

1. **Handling Non-Linearity:** As a decision tree-based model, Random Forest excels at identifying non-linear patterns and complex interactions between features without requiring complex transformations of the input variables.
2. **Log Transformation of the Target Variable (Price):** Our target variable (the price, and *only* the price) underwent a Log transformation (`log_price`). This operation is critical because it brings the price distribution much closer to a normal distribution. With a normalized target distribution, the decision tree algorithm can rely highly effectively on the Mean Squared Error (MSE) cost function, allowing it to make significantly more accurate splits at each node.
3. **Preventing Over-fitting & Optimization:** Contrary to the common assumption that Random Forest inherently prevents over-fitting, we implemented extensive **Cross-Validation (CV)** throughout the training process. We paired CV with rigorous hyperparameter tuning (such as `max_depth`, `min_samples_split`, and `n_estimators`). This process ensured that the model did not simply memorize the training data (over-fitting), while remaining complex enough to capture underlying patterns (avoiding under-fitting).

## 6. Findings, EDA Strategies, and Detailed Research

A major focus of our research involved determining the optimal correlation-based feature filtration strategy. During the EDA phase, we evaluated three primary strategies and generated multiple datasets based on varying thresholds (0.5, 0.6, and 0.7):

* **Strategy A (Standard Inter-Correlation Filter):** Removing features purely based on high multicollinearity between them to reduce redundancy (Datasets 1-3).
* **Strategy B (Target-First Smart Selection):** A greedy, target-optimized approach. First, features were ranked by the strength of their direct correlation with the target variable (`log_price`). The algorithm then evaluated features from the strongest predictor to the weakest, retaining a feature only if it did not exceed the inter-correlation threshold with any stronger, already-retained feature (Datasets 4-6).
* **Strategy C (The Baseline):** Training a model on the entire engineered dataset without removing any features based on correlation, serving as a benchmark to quantify the impact of our filtration strategies.

**Key Findings:** The models demonstrated that correlation filtration was the most significant factor in improving performance. Specifically, when analyzing **Dataset 3** (Strategy A, 0.7 threshold) and **Dataset 6** (Strategy B, 0.7 threshold), we found they yielded the best results. The 0.7 threshold, combined with the Target-First smart selection, successfully retained the features with the highest predictive power while eliminating noisy redundancies. This allowed the Random Forest model to achieve minimal prediction error while maintaining excellent generalization to unseen data.

## 7. Scientific Sources & References

Our algorithmic and methodological choices are backed by recent scientific literature in the fields of machine learning and real estate valuation:

1. **Machine Learning vs. Traditional Models:**
   *Choy, L. H. T., & Ho, W. K. O. (2023). "The Use of Machine Learning in Real Estate Research." Land (MDPI).*
   > "Machine learning algorithms significantly outperform traditional statistical techniques [like Hedonic Pricing] in terms of explanatory power and error minimization in real estate valuation."

2. **Random Forest for Spatial Features:**
   *ISPRS International Journal of Geo-Information.*
   > "Random Forest provides significantly better performance metrics (RMSE, MAE) due to its ability to handle spatial features and non-linear interactions without requiring strict data transformation."

3. **Target-First Feature Selection (Strategy B):**
   *Hall, M. A. (1999). "Correlation-based Feature Selection for Machine Learning." University of Waikato.*
   This foundational research proves mathematically that an ideal feature subset is one where features correlate highly with the target variable, yet exhibit low inter-correlation with each other. This directly validates our Target-First Smart Selection methodology.
   
4. **DBSCAN for Non-Normal Density Noise:**
   *Ester, M., Kriegel, H. P., Sander, J., & Xu, X. (1996). "A density-based algorithm for discovering clusters in large spatial databases with noise (KDD)."*
   This paper justifies the use of DBSCAN over standard statistical means (like Z-scores) for filtering out noise (outliers) in datasets characterized by high variance and non-uniform density, aligning perfectly with our approach to real estate pricing anomalies.
