# Sources and usage

The synthetic banking lakehouse uses deterministic generated transactions. It does not include customer, bank, credit bureau or merchant records. The simulated outcomes are generated from fixed rules so the pipeline can be tested end to end.

The separate payment benchmark uses the anonymized 2013 **Credit Card Fraud Detection** data from the Université Libre de Bruxelles Machine Learning Group and Worldline. Credit the source team including Andrea Dal Pozzolo, Olivier Caelen, Reid Johnson and Gianluca Bontempi. The study retrieves [OpenML dataset 1597 v1](https://www.openml.org/search?type=data&id=1597). See [the original publisher's distribution](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) for source terms. The repository publishes aggregate results and no source records, account identifiers, or transaction-level scores.

The outputs are historical benchmark results for research and education. Currency and account attributes are outside the features and results presented here.
