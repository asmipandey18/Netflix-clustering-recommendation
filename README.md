# Netflix Movie and TV Show Clustering and Recommendation System

A Machine Learning project that aims to group Netflix Movies and TV Shows using **K-Means Clustering** and build a similarity-based recommendation system.

## Project Overview

The goal of this project is to analyze Netflix Movies and TV Shows, identify similar content using unsupervised machine learning, and eventually recommend similar titles based on a user's selected movie or TV show.

The project uses the Netflix Titles dataset and currently focuses on data loading, data cleaning, and feature engineering.

## Dataset

The project uses the Netflix Titles dataset (`netflix_titles.csv`).

**Dataset Information:**
- Total records: 8,807
- Movies: 6,131
- TV Shows: 2,676
- Total columns: 12

**Main Dataset Features:**
- `show_id`
- `type`
- `title`
- `director`
- `cast`
- `country`
- `date_added`
- `release_year`
- `rating`
- `duration`
- `listed_in`
- `description`

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Current Implementation

### 1. Data Loading and Cleaning

- Loaded the Netflix dataset using Pandas.
- Checked the dataset shape and missing values.
- Identified and corrected rows where movie duration was incorrectly stored in the rating column.
- Handled missing values in selected text columns.
- Checked duplicate show IDs and duplicate title-type combinations.
- Analyzed the distribution of Movies and TV Shows.

### 2. Feature Engineering

**Duration Features**
- Extracted numerical values from duration strings.
- Handled missing duration values using the median duration of the corresponding content type.
- Standardized duration values separately for Movies and TV Shows using Z-score standardization.

**Rating Features**
- Grouped original Netflix rating categories into:
  - Kids
  - Teens
  - Adults
  - Other
- Converted rating groups into numerical dummy variables.

**Genre Features**
- Split multiple genres into individual labels.
- Used `MultiLabelBinarizer` to convert genres into binary features.
- Selected the top 15 most frequent genres.

**Content Type Feature**
- Converted content type into a binary feature:
  - Movie = 1
  - TV Show = 0

### 3. Feature Matrix

Combined the following features into a single numerical feature table:

- Standardized duration (`duration_z`)
- Content type (`is_movie`)
- Rating dummy variables
- Top 15 genre features

**Final Feature Matrix:**
- Rows: 8,807
- Columns: 21
- Missing values: 0

This feature matrix is prepared for the next stage of machine learning.

## Project Workflow

1. Dataset loading
2. Data cleaning
3. Feature engineering
4. Feature scaling
5. K-Means clustering
6. Cluster evaluation and analysis
7. Similarity calculation
8. Movie and TV Show recommendations

## Project Status

**Completed:**
- Dataset loading
- Data quality checking and cleaning
- Missing value handling
- Duration feature extraction
- Duration standardization by content type
- Rating feature grouping
- Genre encoding
- Content type encoding
- Feature matrix creation

**Upcoming:**
- Feature scaling
- K-Means clustering
- Cluster evaluation
- Similarity-based recommendation system

## Author

Asmi Pandey