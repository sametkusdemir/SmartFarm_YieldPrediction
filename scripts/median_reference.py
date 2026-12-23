def predict_median(train, inputs):
    """Return predictions in hg/ha and the number of fallback rows."""
    target = "hg/ha_yield"
    keys = ["Item", "Continent"]
    medians = train.groupby(keys)[target].median()
    result = inputs[keys].join(medians, on=keys)[target]
    fallback = int(result.isna().sum())
    by_crop = train.groupby("Item")[target].median()
    return result.fillna(inputs.Item.map(by_crop)).fillna(train[target].median()), fallback
