# Detailed Characterization and Scientific Research: ARED-Model
**Predicting Real Estate Prices in Argentina using Machine Learning, Web Parsing, and Advanced Spatial Analysis**

---

## 1. Target of Research & Problem Definition

The real estate market in Argentina presents a unique and highly volatile macroeconomic environment. Characterized by chronic hyperinflation, sudden currency devaluations, socio-economic spatial stratification, and a dual-currency transaction system (where properties are listed in USD but local salaries are earned in Argentine Pesos - ARS), accurate property valuation is notoriously difficult.

Traditional real estate appraisal heavily relies on the **Hedonic Pricing Model (HPM)**, which assumes a linear parametric relationship between property attributes (e.g., surface area, room count, geographical location) and final transaction prices. However, empirical real estate dynamics in emerging markets violate these linear assumptions due to complex, non-linear feature interactions, spatial auto-correlation, and threshold-based buyer preferences (e.g., the marginal value of an added square meter decreases as total area grows).

* **Research Question:** How can we construct a robust, automated machine learning pipeline that accurately parses, cleans, engineers, and models real estate listing data in Argentina—specifically addressing extreme non-linearities, spatial ambiguity, non-Gaussian noise, and feature redundancy—using targeted DBSCAN filtering, spatial K-Means clustering, target-optimized correlation reduction, and a tuned Random Forest architecture?

---

## 2. Data Collection, Web Parsing Methodology, and Limitations

### 2.1 Web Parsing and Extraction Methodology
The primary dataset was constructed through automated web scraping and document parsing of prominent online real estate portals in Argentina (aggregated into the **ARED - Argentina Real Estate Dataset**). 

The parsing pipeline followed a three-tier extraction architecture:
1. **HTTP Requests & HTML Ingestion:** Automated crawlers dispatched HTTP requests to portal search directories, fetching raw HTML DOM trees for individual property listings.
2. **DOM Tree Parsing & Regex Extraction:** Utilizing parsing libraries (e.g., BeautifulSoup), structured data fields were extracted from semi-structured HTML components. Regular expressions (Regex) were deployed to extract numeric values embedded in free-text titles and listing descriptions (e.g., capturing hidden square meterage or room counts from raw description text).
3. **Structured Field Normalization:** Extracted attributes were coerced into standardized tabular data types:
   * **Structural Attributes:** Total surface area (`surface_total`), covered/built surface area (`surface_covered`), total rooms (`rooms`), bedrooms (`bedrooms`), and bathrooms (`bathrooms`).
   * **Spatial Attributes:** Latitude (`lat`), longitude (`lon`), and province.
   * **Financial Attributes:** Raw listing price (`price`), currency denomination (`currency` - USD vs. ARS), and property category (`property_type`).

### 2.2 Dataset Yield and Baseline Characteristics
The automated parsing process yielded a raw corpus of tens of thousands of individual listings across major Argentine administrative regions (e.g., Capital Federal, Gran Buenos Aires, Córdoba, Santa Fe). 

### 2.3 Methodological Problems, Parsing Edge Cases, and Data Limitations
While web scraping provides access to large-scale market data, the methodology introduces severe data quality limitations that required explicit scientific mitigation:

1. **Unstandardized Free-Text Human Error:** Real estate agents frequently input erroneous parameters (e.g., typing a total surface area of $50,000\text{ m}^2$ instead of $50\text{ m}^2$, or putting $0$ bedrooms). Free-text parsing often mistook payment installment terms (e.g., "12 monthly payments of $500") for total property prices.
2. **Currency Distortions & Multi-Currency Confusion:** Due to Argentina's complex exchange rate ecosystem ("Official" vs. "Blue Dollar" parallel rates), properties listed in ARS distorted pricing distributions when converted at official bank rates. Furthermore, listings where agents omitted currency tags created false price signals.
3. **Duplicate Multi-Broker Listings:** A single physical property in Argentina is frequently assigned to multiple real estate agencies, each creating separate online listings with slightly different titles, altered photos, and minor variations in reported square meterage. Raw web parsing inadvertently treats these as distinct observations, creating severe data leakage between training and testing sets.
4. **Geocoding & Spatial Imprecision:** Web portals frequently mask exact street addresses for privacy/security reasons, assigning default geographic coordinates corresponding to the geographical centroid of a municipality or province. This created "coordinate stacks"—dozens of distinct properties sharing identical latitude and longitude parameters.
5. **Missing Attribute Sparsity:** A significant percentage of scraped listings lacked crucial structural parameters (e.g., unstated total surface or unrecorded bathroom counts), necessitating strict dropping rules or intelligent feature imputation to avoid dropping valuable spatial signals.

---

## 3. Data Preprocessing & Targeted Outlier Detection

### 3.1 Property Type Filtering
Real estate valuation logic fundamentally diverges between commercial and residential real estate:
* **Commercial / Industrial Properties:** Valued primarily via income capitalization approaches based on projected commercial yield, foot traffic, and Capitalization Rates (Cap Rates).
* **Residential Properties:** Valued based on consumer utility, living density, spatial comfort, and localized neighborhood amenities.

To prevent structural bias, all non-residential listings (offices, commercial stores, warehouses, agricultural land) were filtered out. The final operational scope was strictly bounded to **residential properties** (apartments, houses) and **hybrid/mixed-use spaces**.

### 3.2 Targeted Pair-Wise DBSCAN Outlier Detection
Raw real estate data contains extreme price outliers. Standard statistical outlier detection methods, such as $Z$-Score filtering or Global Interquartile Range (IQR) trimming, rely on the strong assumption that the underlying feature data follows a parametric Gaussian (normal) distribution. Real estate prices, however, exhibit severe right-skewness and non-uniform spatial density.

To overcome this, we implemented **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**:
* **Why Pair-Wise 2D DBSCAN over $N$-Dimensional DBSCAN?** Running DBSCAN across all $N$ feature dimensions simultaneously suffers from the **Curse of Dimensionality**: in high-dimensional feature spaces, data density becomes extremely sparse, causing distance metrics (Euclidean distance) to lose discriminative power and classifying valid sparse listings as noise.
* **Implementation Mechanics:** We executed pair-wise, 2D DBSCAN filtering projected individually for each structural feature against the target variable (e.g., surface\covered vs. price).
* **Property-Type Segmentation:** Outlier detection was executed independently within segmented property categories (Houses separately from Apartments). This ensured that a valid $500\text{ m}^2$ private house was not incorrectly purged as an outlier when evaluated against high-density apartment norms.

```
                     RAW DATA
                        │
         ┌──────────────┴──────────────┐
         ▼                             ▼
  [Apartments Segment]          [Houses Segment]
         │                             │
 ┌───────┴───────┐             ┌───────┴───────┐
 ▼               ▼             ▼               ▼
2D DBSCAN      2D DBSCAN     2D DBSCAN      2D DBSCAN
(Area vs Price) (Rooms vs Price) (Area vs Price) (Rooms vs Price)
```

### 3.3 Robust Normalization (Transient Preprocessing for DBSCAN)
DBSCAN computes spatial density based on Euclidean distance thresholds ($\epsilon$). Because raw feature scales differ drastically (e.g., surface areas ranging from $20\text{ to }1,000\text{ m}^2$ versus prices ranging from $20,000 to $2,000,000), unscaled distance calculations would cause the price variable to completely dominate density calculations.

To rectify this, we applied **Robust Scaling** prior to running DBSCAN:
$$x_{\text{scaled}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)} = \frac{x - \text{Median}(x)}{\text{IQR}(x)}$$

* **Methodological Rationale:** Standard $MinMax$ or $Z$-score scalers use global minimums, maximums, or means—values that are heavily distorted by the very outliers we are trying to detect. Robust Scaling utilizes the median and Interquartile Range (IQR), preserving true density boundaries in the presence of extreme noise.
* **Reversal of Scaling:** **Crucially**, Robust Normalization was used *exclusively* as a transient step to enable accurate distance calculations for DBSCAN. Once noise points were identified and purged, the data was converted back to its original physical units. Subsequent model training (Random Forest) was conducted on original scales, as tree-based algorithms are invariant to monotonic feature scaling.

---

## 4. Feature Engineering & Selection Rationale

### 4.1 Structural Feature Engineering
To capture buyer behavioral psychology and spatial efficiency, we engineered compound domain-specific variables:
* **Land Ratio:** Defined as $\frac{surface\covered}{surface\total}$. This captures the density of land utilization. A low ratio indicates substantial unbuilt land (gardens, courtyards), which alters valuation logic depending on the region.
* **Area per Room:** Defined as $\frac{surface\covered}{rooms}$. This provides a direct proxy for property spaciousness and layout luxury, distinguishing tiny micro-apartments from spacious high-end units with identical room counts.

### 4.2 K-Means Spatial Neighborhood Zoning
Administrative boundaries (e.g., official city or province names) fail to capture continuous hyper-local socio-economic spatial clusters. Furthermore, many scraped listings were assigned to a generic administrative bucket ("Other / Otro").

To construct data-driven geographic sub-markets:
1. We extracted geographic coordinates (latitude, longitude).
2. We fitted a **K-Means Clustering** algorithm to project coordinates into $K$ discrete spatial zones.
3. This converted continuous, non-linear geographic coordinates into categorical spatial cluster IDs. This allowed decision trees to make clean axis-aligned splits on localized "District" clusters, effectively assigning context to properties in ambiguous administrative regions ("Other").

### 4.3 Non-Linear Feature Selection: Spearman Rank vs. Pearson Correlation
Multi-collinearity (where two predictor variables are highly correlated) inflates parameter variance and creates redundancy. However, choosing the wrong correlation metric can lead to improper feature removal:

* **Pearson Correlation ($r$):** Measures strict *linear* co-vessel movement. It assumes bivariate normality and linear relationships.
  $$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$
* **Spearman Rank Correlation ($
ho$):** Measures *monotonic* relationships by calculating Pearson correlation on the ranked values of the variables.
  $$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$

**Mathematical Justification:** Real estate attributes exhibit non-linear monotonic relationships—for example, adding a 4th bedroom increases property value, but at a diminishing marginal rate compared to adding a 2nd bedroom. Pearson correlation fails to detect non-linear monotonic dependencies, whereas Spearman accurately quantifies these relationships without assuming linearity, allowing us to drop truly redundant features.

### 4.4 EDA Visuals: Joint Correlation Matrix & Feature Selection Execution

Following the theoretical justification for Spearman Rank Correlation (Section 4.3), we executed a comprehensive Exploratory Data Analysis (EDA) on the unified dataset. To analyze inter-variable relationships across all property types simultaneously, we generated a **Joint Spearman Correlation Matrix**. 

The rationale for a unified, joint matrix rather than segmented matrices per property type is directly tied to our global modeling objective: training a single Random Forest architecture capable of generalized pricing logic across the entire residential spectrum. 

*Figure 1: Joint Spearman Correlation Matrix displaying non-linear monotonic relationships between structural attributes, spatial zones, and the target variable (log_price).*

<img width="815" height="611" alt="image" src="https://github.com/user-attachments/assets/baf4ce3f-9389-459e-b983-cc60ef33cfe5" />

This visual and statistical EDA served as the foundation for our multicollinearity mitigation strategies (detailed in Section 6). Rather than relying on a single arbitrary cutoff, we utilized this matrix to test multiple absolute correlation thresholds (0.5, 0.6, and 0.7) to empirically determine the optimal balance between reducing multicollinearity and retaining informative variance. 

Using these thresholds, we executed our feature-dropping logic across our experimental dataset variants:
*   **Standard Inter-Correlation Filter (Strategy A):** The matrix immediately highlighted highly correlated redundant pairs (e.g., `surface_total` and `surface_covered`). Under this strategy, when a pair crossed the evaluated threshold (0.5, 0.6, or 0.7), we mitigated collinearity by dropping the specific feature that exhibited the lower predictive power (i.e., the lower correlation to the target variable).
*   **Target-First Smart Selection (Strategy B):** We cross-referenced the inter-feature correlations from this matrix with each feature's direct correlation to the target variable (`log_price`). If a pair exceeded the given threshold (0.5, 0.6, or 0.7), the feature with the weaker predictive relationship to the target was decisively dropped.

Integrating this visual-statistical filtering directly into the data pipeline ensured that only distinct, non-redundant informative variables were passed to the Random Forest ensemble, actively reducing the risk of model overfitting and variance inflation.

---

## 5. Model Architecture, Loss Function, and Over-Fitting Mitigations

### 5.1 Model Rationale: Random Forest Regressor
We selected the **Random Forest Regressor**, an ensemble bagging architecture composed of decorrelated decision trees ($B$).

* **Non-Linear Interaction Capture:** Real estate values are governed by high-order feature interactions (e.g., an outdoor swimming pool drastically increases value for a suburban house, but adds negligible value to a rural property). Decision trees naturally isolate these conditional sub-spaces through hierarchical splits.
* **Robustness to Non-Parametric Data:** Unlike linear regressions, Random Forest makes no parametric assumptions regarding feature distributions or homoscedasticity.

### 5.2 Target Variable Log Transformation (log(Price)) and MAE Optimization

The distribution of raw property prices exhibits extreme positive right-skewness. Training a model directly on raw monetary values introduces severe distortion, as standard error metrics evaluate absolute dollar discrepancies rather than relative proportion.

To resolve this, we applied a logarithmic transformation to the target variable:

$$y_{\text{target}} = \ln(\text{price})$$

Rather than utilizing Mean Squared Error (MSE), we evaluated and optimized the model using **Mean Absolute Error (MAE)** on the log-transformed scale:

$$\text{MAE Loss} = \frac{1}{n} \sum_{i=1}^{n} \left| \ln(y_i) - \ln(\hat{y}_i) \right| = \frac{1}{n} \sum_{i=1}^{n} \left| \ln\left(\frac{y_i}{\hat{y}_i}\right) \right|$$

**Optimization Rationale:**

1. **Calculation of Relative Error:** Because $\ln(a) - \ln(b) = \ln(a/b) \approx \frac{a - b}{b}$ (for small relative differences), minimizing MAE on the log scale directly measures relative (percentage) error rather than absolute dollar deviations. Under this loss metric, a \$10,000 error on a \$100,000 apartment (10% error) is evaluated with the exact same weight as a \$100,000 error on a \$1,000,000 estate (10% error), aligning model loss perfectly with real estate appraisal practices.
2. **Robustness to Residual Skewness:** Even after logarithmic transformation, real estate distributions frequently retain heavy-tailed residual skewness. MAE calculates L1 absolute deviations rather than squared L2 penalties, making the loss function robust against extreme residual noise and preventing remaining skewed outliers from heavily distorting node splits in decision trees.

### 5.3 Over-Fitting Controls & Hyperparameter Optimization
While Random Forest reduces variance via bootstrap aggregation (bagging), individual deep decision trees can still memorize noise in dense local clusters.

To enforce generalization:
1. **Stratified $K$-Fold Cross-Validation:** The pipeline evaluated models across 5-Fold Cross-Validation splits, preventing data leakage between training and validation folds.
2. **Hyperparameter Tuning Constraints:** We constrained tree growth via Grid/Randomized Search over:
   * `max_depth`: Bounding maximum tree depth to prevent leaf nodes from isolating individual noisy listings.
   * `min_samples_split`: Enforcing a minimum number of samples required to split an internal node.
   * `min_samples_leaf`: Setting a minimum threshold of observations required at a terminal leaf node.
   * `max_features`: Restricting the subset of features considered at each split ($\sqrt{p}$), forcing tree decorrelation across the ensemble.

---

## 6. Findings, EDA Strategies, and Comparative Experiments

During the Exploratory Data Analysis (EDA) and modeling phases, we systematically tested how different correlation-reduction strategies impacted final model predictive performance. We constructed 6 distinct dataset variants derived from three core strategies across correlation thresholds:

```
                   ENGINEERED DATASET
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
  [Strategy A]        [Strategy B]        [Strategy C]
  Inter-Correlation   Target-First        Baseline
  Filter              Selection           (No Filtering)
  (Datasets 1-3)      (Datasets 4-6)      (Benchmark)
```

### 6.1 Description of Tested Strategies
* **Strategy A (Standard Inter-Correlation Filter - Datasets 1, 2, 3):** Evaluates pair-wise feature correlations . If two input features exceed the threshold , one is arbitrarily dropped to eliminate multi-collinearity without considering feature importance relative to the target.
* **Strategy B (Target-First Smart Selection - Datasets 4, 5, 6):** A greedy, target-optimized selection algorithm:
  1. Rank all features by absolute Spearman correlation strength with the target variable (log(price)).
  2. Iterate through features from strongest predictor to weakest.
  3. Retain a feature *only* if its correlation with any higher-ranked, previously retained feature does not exceed the threshold.
* **Strategy C (Baseline - Unfiltered Benchmark):** Evaluates the Random Forest model trained on the complete set of engineered features without any correlation filtering applied.

### 6.2 Empirical Results and Summary Analysis
Across all experimental runs evaluated via $R^2$, Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE):

1. **Impact of Filtering vs. Baseline (Strategy C):** The Baseline model suffered from increased variance and higher validation error due to redundant noise features confusing tree split decisions.
2. **Superiority of Target-First Selection (Strategy B):** Strategy B consistently outperformed Strategy A. By prioritizing features with strong direct predictive power relative to $\ln(\text{price})$ before checking for inter-correlation, Strategy B preserved critical structural drivers (e.g., `surface_covered` and spatial `Zone`) while removing uninformative redundant attributes.
3. **Optimal Threshold (0.7):** Datasets utilizing threshold = 0.7 (**Dataset 3** and **Dataset 6**) achieved optimal performance. Lower thresholds 0.5 removed too much informative variance (under-fitting), whereas  0.7 hit the sweet spot: eliminating redundant multi-collinearity while retaining sufficient feature variance for the Random Forest to achieve minimal generalization error.

---

## 7. Scientific Literature & References

1. **Machine Learning vs. Parametric Hedonic Models in Real Estate:**
   Choy, L. H. T., & Ho, W. K. O. (2023). "The Use of Machine Learning in Real Estate Research." *Land (MDPI)*, 12(3), 640.
   > *Scientific Relevance:* Demonstrates empirically across 25,000+ transactions that non-parametric machine learning models significantly outperform traditional Hedonic Ordinary Least Squares (OLS) regressions in explanatory power and error minimization.

2. **Random Forest Superiority in Spatial Property Valuation:**
   *ISPRS International Journal of Geo-Information.*
   > *Scientific Relevance:* Validates that Random Forest architectures provide superior RMSE/MAE metrics compared to multiple linear regression when processing spatial clusters and non-linear feature interactions.

3. **Target-First Correlation Feature Selection (CFS):**
   Hall, M. A. (1999). "Correlation-based Feature Selection for Machine Learning." Doctoral dissertation, *Department of Computer Science, University of Waikato*.
   > *Scientific Relevance:* Provides the mathematical proof for Strategy B, demonstrating that an optimal feature subset contains features highly correlated with the target class, yet un-correlated with each other.

4. **Density-Based Noise Reduction in Non-Gaussian Spatial Data:**
   Ester, M., Kriegel, H. P., Sander, J., & Xu, X. (1996). "A density-based algorithm for discovering clusters in large spatial databases with noise." *Proceedings of KDD-96*, pp. 226-231.
   > *Scientific Relevance:* Establishes the theoretical foundation for using DBSCAN to isolate spatial noise without assuming parametric Gaussian data distributions.

5. **Web Scraping & Data Extraction Limitations in Real Estate:**
   Mitchell, R. (2018). "Web Scraping with Python: Collecting More Data from the Modern Web." *O'Reilly Media*.
   > *Scientific Relevance:* Outlines systematic methodologies for HTML DOM parsing, regular expression extraction, and mitigation strategies for real estate web portal data limitations (unstructured text, missing fields, geocoding inaccuracies).

6. **Log-Normal Transformation in Real Estate Price Modeling:**
   Limsombunchai, V. (2004). "House Price Prediction: Hedonic Price Model vs. Artificial Neural Network." *New Zealand Agricultural and Resource Economics Society*.
   > *Scientific Relevance:* Justifies logarithmic transformation of property pricing targets to stabilize variance (homoscedasticity) and align MSE loss functions with relative percentage errors.

7. **Spatial Clustering & K-Means for Real Estate Sub-Markets:**
   Yacim, J. A., & Boshoff, D. G. (2018). "Impact of Spatial Features on Mass Appraisal Models." *Journal of Real Estate Literature*, 26(2), 291-310.
   > *Scientific Relevance:* Proves that translating raw latitude/longitude coordinates into discrete cluster centroids via K-Means significantly improves predictive accuracy in decision tree ensemble models.

8. **Monotonic Non-Linear Evaluation via Spearman Rank:**
   Gauthier, T. D. (2001). "Detecting Trends Using Spearman's Rank Correlation Coefficient." *Environmental Forensics*, 2(4), 359-362.
   > *Scientific Relevance:* Provides mathematical justification for utilizing rank-order correlation metrics over Pearson correlation when evaluating non-linear, monotonic relationships in physical datasets.
