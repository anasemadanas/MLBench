export const SUPERVISED_DEFAULTS = Object.freeze({
  foldCount: "5", repeatCount: "10", leaveP: "1", leaveGroupsP: "1", timeGap: "0", timeTestSize: "",
  trainingSize: "70", testSize: "0.2", randomState: "42", aucAggregation: "pooled_oof", metricAverage: "weighted",
  positiveClass: "", numericImputation: "median", imputationNeighbors: "5", imputationMaxIter: "5",
  numericFillValue: "0", categoricalFillValue: "missing", missingIndicators: false,
  categoricalImputation: "most_frequent", featureScaling: "auto", categoricalEncoding: "onehot",
  rowNormalization: "none", numericTransform: "none", powerMethod: "yeo-johnson",
  quantileOutput: "uniform", quantileCount: "100", clipQuantile: "0", minCategoryFrequency: "1", hashingFeatures: "256",
  featureExtraction: "none", polynomialDegree: "2", polynomialInteractionOnly: false, featureComponents: "2",
  targetEncoderCv: "5", maxCategories: "1000", discretization: "none", discretizationBins: "5",
  featureSelection: "none", featureSelectionK: "10", featureSelectionThreshold: "0", featureSelectionPercentile: "20", featureSelectionAlpha: "0.05",
  featureSelectionMax: "10", featureSelectionStep: "0.2", featureSelectionScore: "f", optimizationMethod: "none",
  optimizationCv: "3", optimizationNIter: "10", optimizationScoring: "", optimizationSpaces: "{}",
  debugDetails: false, permutationImportance: false, maxRows: "All rows", customMaxRows: "",
});

export const PARADIGM_DEFAULTS = Object.freeze({
  unsupervised: Object.freeze({ unsupImputation: "median", unsupNumericFillValue: "0", unsupCategoricalImputation: "most_frequent", unsupCategoricalFillValue: "missing", unsupScaling: "standard", unsupEncoding: "onehot", unsupHashingFeatures: "256", unsupNumericTransform: "none", unsupPowerMethod: "yeo-johnson", unsupQuantileOutput: "uniform", unsupQuantileCount: "100", unsupRowNormalization: "none", unsupFeatureExtraction: "none", unsupPolynomialDegree: "2", unsupFeatureComponents: "2", unsupPolynomialInteractionOnly: false, unsupMissingIndicators: false, unsupervisedSeed: "42" }),
  semi_supervised: Object.freeze({ labeledRatio: "30", semiSeed: "42" }),
  self_supervised: Object.freeze({ sslSeed: "42" }),
  reinforcement: Object.freeze({
    rlEpisodes: "500", rlEvaluationEpisodes: "100", rlMaxSteps: "100", rlLearningRate: "0.1",
    rlDiscount: "0.95", rlEpsilon: "0.1", rlSeed: "42", rlRows: "4", rlColumns: "4",
  }),
});

export function applyControlDefaults(getElement, defaults) {
  for (const [id, value] of Object.entries(defaults)) {
    const element = getElement(id);
    if (!element) continue;
    if (element.type === "checkbox") element.checked = Boolean(value);
    else element.value = value;
  }
}

export function resetConfigurationControls(getElement, defaults) {
  applyControlDefaults(getElement, defaults);
  for (const id of Object.keys(defaults)) {
    const element = getElement(id);
    if (element) element.dispatchEvent(new Event("change", { bubbles: true }));
  }
}
