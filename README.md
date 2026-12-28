# California House Price Prediction

A linear regression model that predicts median house values using the California Housing dataset from scikit-learn, with a Flask web app that shows each prediction in US dollars.

## Project Overview

The project covers:

1. Data inspection and exploratory data analysis (EDA)
2. Data cleaning
3. Model training with a scikit-learn pipeline
4. Model evaluation and cross-validation
5. Interpretation of model coefficients
6. Saving the model with joblib
7. Serving predictions through a Flask web app

## Dataset

The data is loaded with `fetch_california_housing`. It is downloaded automatically on first use, so an internet connection is needed.

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group (in tens of thousands of US dollars) |
| `HouseAge` | Median house age in the block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

**Target:** `MedHouseVal`, the median house value in units of $100,000. A prediction of `2.5` means $250,000.

The dataset has 20,640 rows and 9 columns (8 features and the target), all numeric, with no missing values or duplicates.

## Workflow

### Exploratory Data Analysis

- Checks for missing values and duplicate rows
- Histograms of the target and features
- Box plots for outlier analysis
- Correlation heatmap (`MedInc` has the strongest correlation with the target, 0.688)
- Scatter plot of median income against house value
- Geographic scatter plot of house values by longitude and latitude

### Data Cleaning

The target is capped in this dataset, so rows with `MedHouseVal >= 5.0` are removed before modelling. This leaves 19,648 rows.

### Modelling

- 80/20 train/test split (`random_state=42`): 15,718 training rows and 3,930 test rows
- Pipeline: `StandardScaler` followed by `LinearRegression`

### Evaluation

- MAE, MSE, RMSE and R² on the test set
- 5-fold cross-validation (shuffled, `random_state=42`) on the training set, scored by RMSE
- Actual vs predicted plot
- Residual plot

## Results

| Test set metric | Value |
|---|---|
| MAE | 0.48 (about $48,000) |
| MSE | 0.41 |
| RMSE | 0.64 (about $64,000) |
| R² | 0.57 |

**5-fold cross-validation (training set):** mean RMSE of 0.6337 ± 0.0115.

The cross-validation RMSE is close to the test RMSE, which suggests the model performs consistently on unseen data. It explains about 57% of the variation in house values in the test set.

## Model Coefficients

These are the coefficients of the saved model. They apply to standardised features.

| Feature | Coefficient |
|---|---|
| `Latitude` | -0.809 |
| `Longitude` | -0.786 |
| `MedInc` | 0.673 |
| `AveBedrms` | 0.275 |
| `AveRooms` | -0.246 |
| `HouseAge` | 0.100 |
| `AveOccup` | -0.037 |
| `Population` | 0.006 |

Related features (such as `AveRooms` and `AveBedrms`, or `Latitude` and `Longitude`) affect each other's coefficients, so these values should not be read as independent effects.

## Project Structure

```
.
├── notebook.ipynb              # Analysis notebook
├── app.py                      # Flask web application
├── train.py                    # EDA, training, evaluation and model saving
├── predict.py                  # Loads the saved model and predicts one sample
├── house_price_reg_model.pkl   # Saved pipeline (scaler + model)
├── requirements.txt            # Dependencies
└── templates/
    ├── frontend.html           # Input form
    └── result.html             # Prediction and editable inputs
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<Mubaraq2023>/california-house-price-prediction.git
cd california-house-price-prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Explore the notebook

Open `notebook.ipynb` in Jupyter to see the analysis, plots and results. To run it, install Jupyter with `pip install notebook`.

### Train the model

```bash
python train.py
```

This displays the plots, prints the evaluation results and saves `house_price_reg_model.pkl`. Close each plot window to continue.

### Make a sample prediction

```bash
python predict.py
```

### Run the web app

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser, enter the eight feature values and select **Predict House Price**. Press `Ctrl + C` in the terminal to stop the app.

The result page shows the predicted value in dollars to two decimal places, along with the raw model output. You can edit the values there and select **Recalculate**, or select **Start Fresh** to return to an empty form.

### Example input

| Feature | Value |
|---|---|
| `MedInc` | 5.036 |
| `HouseAge` | 45 |
| `AveRooms` | 4.871 |
| `AveBedrms` | 0.957 |
| `Population` | 883 |
| `AveOccup` | 2.38 |
| `Latitude` | 34.00 |
| `Longitude` | -118.42 |

**Predicted value:** $277,732.75

`app.py` runs with `debug=True`, which is for local development only.

## Built With

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Flask, Bootstrap, joblib and Gunicorn.

## Limitations

- Linear regression may miss non-linear patterns, especially location effects.
- Rows with values of 5.0 ($500,000) and above were removed, so the model is not suited to higher-priced areas.
- The dataset comes from the 1990 US census, so predictions do not reflect current house prices.