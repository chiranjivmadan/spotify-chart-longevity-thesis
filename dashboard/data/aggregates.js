/* Final thesis aggregates only. No individual observations. */
window.THESIS_DATA = {
  "thesisTitle": "Predicting Post-Entry Chart Longevity in the Spotify Global Top 200: Early Chart Performance and Song Characteristics",
  "n": 1014,
  "earlyWeeks": 4,
  "futureStart": 5,
  "futureEnd": 52,
  "futureRange": [
    0,
    48
  ],
  "grouped": {
    "F1_YEAR": {
      "mae": 6.319297986173997,
      "rmse": 10.735396139258059,
      "mean_prediction_bias": -0.002629692590253845
    },
    "F3_YEAR": {
      "mae": 6.228854664353637,
      "rmse": 10.837427599786702,
      "mean_prediction_bias": -0.10227614847687706
    },
    "LEX_YEAR": {
      "mae": 6.071667069242872,
      "rmse": 10.81823873302413,
      "mean_prediction_bias": -0.11880740471697522
    },
    "H3_YEAR": {
      "mae": 6.073578395843935,
      "rmse": 10.753411492552521,
      "mean_prediction_bias": -0.1674103260738189
    }
  },
  "benchmarks": {
    "mean": {
      "mae": 8.839,
      "rmse": 12.54
    },
    "median": {
      "mae": 6.599,
      "rmse": 14.164
    }
  },
  "temporal": {
    "2019": {
      "F1_YEAR": {
        "mae": 6.9376436381080495,
        "rmse": 11.136538474273973
      },
      "F3_YEAR": {
        "mae": 7.005938436206594,
        "rmse": 11.445152302750039
      },
      "H3_YEAR": {
        "mae": 7.296008552857276,
        "rmse": 11.805099960379842
      },
      "LEX_YEAR": {
        "mae": 7.103887658229918,
        "rmse": 11.699956445224416
      }
    },
    "2020": {
      "F1_YEAR": {
        "mae": 4.571110457937799,
        "rmse": 9.15371196930715
      },
      "F3_YEAR": {
        "mae": 4.774333441457834,
        "rmse": 9.529474639018002
      },
      "H3_YEAR": {
        "mae": 3.940942067918159,
        "rmse": 8.438314083313275
      },
      "LEX_YEAR": {
        "mae": 4.105398550332386,
        "rmse": 8.848436075977531
      }
    }
  },
  "temporalN": {
    "train": 628,
    "2019": 341,
    "2020": 45
  },
  "lexical": {
    "mae": {
      "gain": 0.15718759511076552,
      "low": -0.0014481138915817691,
      "high": 0.31622829672663905
    },
    "rmse": {
      "gain": 0.01918886676257081,
      "low": -0.2290249555784914,
      "high": 0.2603359277344416
    }
  },
  "h3": {
    "binary": {
      "roc_auc": 0.9248623348017622,
      "pr_auc": 0.8815996670343127,
      "accuracy": 0.903353057199211,
      "precision_positive_predictive_value": 0.8803418803418803,
      "recall_sensitivity": 0.9074889867841409,
      "specificity": 0.9
    },
    "positive": {
      "n_positive": 454.0,
      "mae_positive_count": 11.835285991934603,
      "rmse_positive_count": 15.250705133492392
    }
  },
  "folds": 5,
  "components": 276,
  "resamples": 5000,
  "zeroFuture": 560,
  "zeroFuturePct": 55.23,
  "earlyVsMedianGain": 0.2793213432145629,
  "period": "2017–2021"
};