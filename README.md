# 📄 ARED-Model: One-Pager
**Argentina Real Estate Dataset - Price Prediction Modeling**
*Academic Project @ Holon Institute of Technology (HIT)*

---

## 🎯 The Problem
The Argentine real estate market is highly dynamic and influenced by a complex web of economic variables, regional differences, and property-specific features. Accurately valuing properties or understanding market trends manually is time-consuming and prone to human error, making it difficult for buyers, sellers, and investors to make data-driven decisions.

## 💡 The Solution
The **ARED-Model** is a machine learning pipeline designed to analyze the Argentina Real Estate Dataset. By processing thousands of property listings, the model automatically evaluates key features—such as location, property type, surface area, and amenities—to predict real estate values and uncover underlying market trends with high accuracy. 

## 🔬 Scientific Research & Methodology
Our research focused on extracting actionable insights from raw real estate data through rigorous data science methodologies:

* **Data Preprocessing & Cleaning:** Handling missing values, standardizing formats, and filtering out extreme outliers (which are highly common in raw real estate pricing data).
* **Feature Engineering & Data Filtering:** We focused exclusively on residential properties (apartments and houses) as well as hybrid (mixed-use) spaces. To enhance the model's predictive power, we engineered new structural features, such as the land ratio and the average area per room. Additionally, we applied K-Means clustering to categorize and assign properties into distinct geographical zones based on their location.
* **Algorithm Implementation:** We utilized **DBSCAN** for outlier detection and **K-Means** to create geographical zones. Because the relationships between real estate features are non-linear, we specifically applied **Spearman rank correlation** to filter out redundant variables and trained a **Random Forest Regressor**, which is highly effective at capturing complex, non-linear patterns to predict property values.
* **Validation:** Utilizing cross-validation techniques to ensure the model avoids overfitting and generalizes well to new, unseen property listings.

## 🏗️ Technologies Used
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn
* **Data Visualization:** Matplotlib, Seaborn

## 👥 The Team
* ***[Mayya]*** - *[Team lead]*
* **[Roey Malka]** - *[Hit student]*
* **[Ori Geva]** - *[Hit student]*
