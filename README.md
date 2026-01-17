# Adult Census Income Analysis

## Overview

This repository contains the comprehensive analysis of the **Adult Census Income Dataset** (also known as the Census Income Dataset) from the UCI Machine Learning Repository. The project focuses on Exploratory Data Analysis (EDA), data preprocessing, and machine learning modeling to predict whether an individual's annual income exceeds $50,000.

The analysis is presented in a LaTeX document (`main.tex`) that covers the entire workflow, from data understanding to advanced predictive modeling. The project was completed as part of the **Exploratory Data Analysis & Unsupervised Learning** course at the Institute of Technology of Cambodia.

## Project Objectives

- Perform thorough Exploratory Data Analysis (EDA) to understand dataset structure and quality.
- Clean and preprocess data by handling missing values, duplicates, outliers, and skewed distributions.
- Identify patterns and relationships between demographic variables and income levels.
- Implement machine learning models for accurate income classification.
- Utilize unsupervised learning techniques (PCA, Clustering) for data exploration.

## Dataset Description

The Adult Census Income Dataset originates from the 1994 U.S. Census database and contains demographic, social, and economic attributes:

- **Age**: Continuous variable representing individual age.
- **Workclass**: Employment sector (e.g., private, government, self-employment).
- **Education-num**: Ordinal representation of education level.
- **Marital-status & Relationship**: Categorical variables describing family structure.
- **Occupation**: Type of job.
- **Race & Sex**: Demographic attributes.
- **Capital-gain & Capital-loss**: Investment profits/losses.
- **Hours-per-week**: Weekly working hours.
- **Native-country**: Country of origin.
- **Income**: Target variable (≤50K or >50K).

## Project Structure

```
.
├── main.tex                    # Main LaTeX document
├── README.md                   # Project documentation
├── AMS.png                     # Institute logo
├── ITC.jpg                     # Institute logo
├── Final_Project_Instruction_EDA.pdf  # Project instructions
├── Clean/                      # Data cleaning and preprocessing
│   ├── adult_clean.ipynb       # Cleaning notebook
│   ├── adult_cleaned.csv       # Cleaned dataset
│   ├── clean_note.txt          # Cleaning notes
│   ├── clean.md                # Cleaning documentation
│   └── clean-image/            # Cleaning visualizations
├── EDA/                        # Exploratory Data Analysis
│   ├── EDA_part.ipynb          # EDA notebook
│   ├── extract_and_modify_eda.py  # EDA scripts
│   ├── run_eda_export.py       # EDA export script
│   └── EDA-image/              # EDA visualizations
├── ML/                         # Machine Learning models
│   ├── Feature_Type_Comparison.ipynb  # Feature comparison
│   ├── Machine_Learning_Technical_Report.md  # ML report
│   ├── ML_Final_Submission.ipynb  # Final ML notebook
│   ├── Plotly_Visualization.ipynb  # Interactive visualizations
│   └── ml-image/                # ML visualizations
├── pic_EDA/                    # Additional EDA plots
└── EDA-image/                  # EDA image duplicates
```

## Key Findings

### Data Preprocessing

- Handled missing values encoded as "?" using mode imputation.
- Removed 24 duplicate records.
- Applied IQR capping for outliers in `hours-per-week`.
- Log-transformed `capital-gain` and `capital-loss` to reduce skewness.
- Removed redundant `education` feature, keeping `education-num`.

### Exploratory Data Analysis

- **Target Imbalance**: Dataset shows class imbalance (78% ≤50K, 22% >50K).
- **Key Predictors**: Age, education level, marital status, and occupation strongly correlate with income.
- **Demographic Insights**: Higher income associated with older age, higher education, married status, and professional occupations.
- **Correlation**: Weak linear relationships among numerical features, reducing multicollinearity concerns.

### Machine Learning Results

- **Baseline Accuracy**: ~85% with naive feature combination.
- **Final Model**: Gradient Boosting Classifier achieving **87.80% accuracy**.
- **Key Features**: Relationship status, capital gain, education, and engineered experience proxy.
- **Unsupervised Analysis**: PCA and K-Means revealed natural data groupings aligning with income classes.

## Installation and Requirements

### Prerequisites

- LaTeX distribution (e.g., TeX Live, MiKTeX) for compiling `main.tex`.
- Python 3.7+ for running notebooks.
- Jupyter Notebook or Google Colab for interactive analysis.

### Python Dependencies

Install required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn plotly
```

### Compiling the LaTeX Document

```bash
pdflatex main.tex
```

## Usage

1. **Data Cleaning**: Run `Clean/adult_clean.ipynb` to preprocess the raw dataset.
2. **EDA**: Execute `EDA/EDA_part.ipynb` for exploratory analysis and visualizations.
3. **Machine Learning**: Use `ML/ML_Final_Submission.ipynb` for model training and evaluation.
4. **Interactive Visualizations**: Open `ML/Plotly_Visualization.ipynb` for dynamic plots.
5. **Compile Report**: Run `pdflatex main.tex` to generate the PDF report.

### Online Notebooks

- [Data Cleaning Notebook](https://colab.research.google.com/drive/1dmkDTPj6kzqV7gYN1_2Cjkb57vNQWEvu?usp=sharing)
- [EDA Notebook](https://colab.research.google.com/drive/1r65tuuJSIRVHpty6GZ_DS_d3wDoq4704?usp=sharing)
- [ML Modeling Notebook](https://colab.research.google.com/drive/1Z--87Oli1L4v5lJq_MUY8IZ4_X_qLyQa?usp=sharing)

## Contributors

**Group I5-AMS-C-04**

- **THY CHANTHA** (e20210220): Modeling and Advanced Analysis (PCA, Clustering, Predictive Models, Visualization)
- **SUN SOKUNTHEARY** (e20211737): Exploratory Data Analysis (EDA) and Visualization
- **SEK SOMUNINEATH** (e20210929): Data Preprocessing, Cleaning, and Feature Handling

**Lecturers**

- **Dr. HAS Sothea** (Course Instructor)
- **Ms. UANN Sreyvi** (Teaching Assistant)

## Academic Information

- **Institution**: Institute of Technology of Cambodia
- **Department**: Applied Mathematics and Statistics
- **Academic Year**: 2025-2026
- **Subject**: Exploratory Data Analysis & Unsupervised Learning

## References

1. UCI Machine Learning Repository. Adult Dataset. Available at: [https://archive-beta.ics.uci.edu/dataset/2/adult](https://archive-beta.ics.uci.edu/dataset/2/adult)
2. Data Cleaning Notebook (Google Colab). Available at: [https://colab.research.google.com/drive/1dmkDTPj6kzqV7gYN1_2Cjkb57vNQWEvu?usp=sharing](https://colab.research.google.com/drive/1dmkDTPj6kzqV7gYN1_2Cjkb57vNQWEvu?usp=sharing)
3. Exploratory Data Analysis Notebook (Google Colab). Available at: [https://colab.research.google.com/drive/1r65tuuJSIRVHpty6GZ_DS_d3wDoq4704?usp=sharing](https://colab.research.google.com/drive/1r65tuuJSIRVHpty6GZ_DS_d3wDoq4704?usp=sharing)
4. Machine Learning Modeling Notebook (Google Colab). Available at: [https://colab.research.google.com/drive/1Z--87Oli1L4v5lJq_MUY8IZ4_X_qLyQa?usp=sharing](https://colab.research.google.com/drive/1Z--87Oli1L4v5lJq_MUY8IZ4_X_qLyQa?usp=sharing)
5. Course Material: EDA ITC. Available at: [https://hassothea.github.io/EDA_ITC/](https://hassothea.github.io/EDA_ITC/)
6. TP Material: EDA ITC. Available at: [https://github.com/hassothea/EDA_ITC/tree/main/Solutions](https://github.com/hassothea/EDA_ITC/tree/main/Solutions)
7. Scikit-Learn Documentation. Available at: [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)

## License

This project is for academic purposes. Please cite appropriately if using any part of this work.
