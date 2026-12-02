using NaturalLanguageActionClassifier;
using Newtonsoft.Json;
using Newtonsoft.Json.Converters;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using UnityEngine;

[Serializable]
public struct SlotVector
{
    public float intend_char;
    public float intend_word;
    public float target_char;
    public float target_word;
    public float context_char;
    public float context_word;
    public float action_char;
    public float action_word;
}

[JsonConverter(typeof(StringEnumConverter))]
public enum SlotFeature
{
    Intend = 0,
    Target = 1,
    Context = 2,
    Qualifier = 3,
    Domain = 4,
    issue = 5,
    Action = int.MaxValue,
}

/*[Serializable]
public readonly struct StatisticalFeature
{
    private readonly Dictionary<SlotFeature, string> _slotFeature;
    public string SlotFeatures(SlotFeature feature) => _slotFeature.GetValueOrDefault(feature);

    public string Intend => _slotFeature?.GetValueOrDefault(SlotFeature.Intend) ?? Normalizer.NULL_LABEL;
    public string Target => _slotFeature?.GetValueOrDefault(SlotFeature.Target) ?? Normalizer.NULL_LABEL;
    public string Context => _slotFeature?.GetValueOrDefault(SlotFeature.Context) ?? Normalizer.NULL_LABEL;

    [JsonConstructor]
    public StatisticalFeature(string Intend, string Target, string Context)
    {
        _slotFeature = new()
        {
            { SlotFeature.Intend, Intend },
            { SlotFeature.Target, Target },
            { SlotFeature.Context, Context },
        };
    }
}*/

[Serializable]
public readonly struct StatisticalWeight
{
    public readonly float intendWeight;
    public readonly float targetWeight;
    public readonly float contextWeight;
    public readonly float characterWeight;
    public readonly float wordWeight;

    [JsonConstructor]
    public StatisticalWeight(float w1, float w2, float w3, float w4, float w5)
    {
        intendWeight = w1;
        targetWeight = w2;
        contextWeight = w3;
        characterWeight = w4;
        wordWeight = w5;
    }
}

public class StatisticalMatcher : MonoBehaviour, ITrain
{
    [Header("JSON")] public TextAsset pre_trained;
    public TextAsset label_data;
    private Dictionary<string, Dictionary<SlotFeature, string>> feature_table;
    public IEnumerable<string> Actions => feature_table.Keys;
    [SerializeField] private UsedModel usedModel;
    [SerializeField] private WeightOptimizer optimizer;

    // =========================================================
    // Components
    // =========================================================

    private readonly List<ActionTrainingSample> samples = new();
    public static readonly Dictionary<(SlotFeature, string), int> keyset = new();

    private readonly FeatureScorer featureScorer = new();

    private SlotMatcher slotMatcher;

    private readonly MatchDecision decision = new();

    // =========================================================
    // Weights
    // =========================================================

    //public float[] weights = { 1f,1f, 1f,1f, 1f,1f, 1f,1f };
    //public Dictionary<string, float[]> weights;
    public Dictionary<string, Dictionary<SlotFeature, Vector2>> model = new();
    //[SerializeField] private
        public SlotFeature[] usedFeatures;
    public static bool TryGetWeight(IReadOnlyDictionary<string, Dictionary<SlotFeature, Vector2>> model, (SlotFeature, string) feature, out Vector2 weight)
    {
        weight = Vector2.one;
        return model.TryGetValue(feature.Item2, out var weights) && weights.TryGetValue(feature.Item1, out weight);
    }

    //public Dictionary<(SlotFeature, string), IsolatedSample> isolatedSamples = new();
    //public NeuralModel model;

    public bool WasPreTrained => pre_trained != null;

    private void MakeSlotMatcher()
    {
        slotMatcher = new(featureScorer);
        slotMatcher.CharacterWeight = 1f;
        slotMatcher.WordWeight = 1f;
    }

    private void Start()
    {
        feature_table = JsonConvert.DeserializeObject<Dictionary<string, Dictionary<SlotFeature, string>>>(label_data.text);
        if (usedModel != null)
            usedModel.Model = this;
    }

    // =========================================================
    // Build
    // =========================================================

    //void ITrain.Train(ActionDatabase database) => Build(database);

    private void Build(List<TrainingSample> trainSamples, Dictionary<string, Dictionary<SlotFeature, string>> feature_table)
    {
        MakeSlotMatcher();

        Dictionary<string, ActionTrainingSample> sampleCache = new();
        keyset.Clear();

        foreach (TrainingSample trainSample in trainSamples)
        {
            string normalized = trainSample.Text.Normalize();

            var ngram = FeatureScorer.ExtractCharacterNGrams(normalized);
            var words = FeatureScorer.TokenizeWords(normalized);

            if (!sampleCache.TryGetValue(trainSample.Action, out ActionTrainingSample sample))
            {
                sample = new(trainSample.Action, feature_table.GetValueOrDefault(trainSample.Action));
                sampleCache[trainSample.Action] = sample;
            }

            sample.Populate(ngram, words);
            foreach ((SlotFeature key, string value) in sample.Feature)
                keyset.AddInto((key, value), 1);
            //keyset.AddInto((SlotFeature.Action, sample.ActionId), 1);
        }

        samples.Clear();
        foreach (var sample in sampleCache.Values)
        {
            samples.Add(sample);
        }

        featureScorer.Build(samples);

        UnityEngine.Debug.Log(samples.Count);
    }

    /*private void Build(ActionDatabase database)
    {
        MakeSlotMatcher();

        samples.Clear();

        foreach (ActionDefinition definition in database.actions)
        {
            ActionTrainingSample sample = new(definition.action_id, new( definition.intend, definition.target, definition.context));

            foreach (string text in definition.positive)
            {
                string normalized = text.Normalize();
                FeatureScorer.PopulateTF(sample.charFRQ, FeatureScorer.ExtractCharacterNGrams(normalized));
                FeatureScorer.PopulateTF(sample.wordFRQ, FeatureScorer.TokenizeWords(normalized));
            }

            //NormalizeDictionary(sample.Positive);

            samples.Add(sample);
        }

        featureScorer.Build(samples);

        UnityEngine.Debug.Log(samples.Count);
    }*/

    /*public (string, string[], double) Predict(string input, int top = 5)
    {
        var stopwatch = Stopwatch.StartNew();
        Vector2[] ws = weights.ToVector2Array();
        var result = Match(input, ws[0], ws[1], ws[2], ws[3], top);
        stopwatch.Stop();
        if (result == null || result.Count == 0)
            return (Normalizer.NULL_ID, System.Array.Empty<string>(), stopwatch.Elapsed.TotalMilliseconds);
        return (result[0].ActionId, result.Select(x => x.ToString()).ToArray(), stopwatch.Elapsed.TotalMilliseconds);
    }*/

    // =========================================================
    // Match
    // =========================================================

    public Dictionary<(SlotFeature,string),Vector2> TextToScoreMap(string text)
    {
        string current = text.Normalize();

        List<string> grams = FeatureScorer.ExtractCharacterNGrams(current);
        Dictionary<string, int> charTf = new();
        FeatureScorer.PopulateTF(charTf, grams);

        string[] words = FeatureScorer.TokenizeWords(current);
        Dictionary<string, int> wordTf = new();
        FeatureScorer.PopulateTF(wordTf, words);

        return slotMatcher.Match5(charTf, wordTf, samples);
    }

    /*public string ScoreMapToScore(Dictionary<(SlotFeature, string), Vector2> featureScore, Vector2 v1, Vector2 v2, Vector2 v3, Vector2 v4)
    {
        Dictionary<(SlotFeature, string), float> cache = new();
        foreach ((var key, int size) in keyset)
        {
            Vector2 weight = key.Item1 switch
            {
                SlotFeature.Intend => v1,
                SlotFeature.Target => v2,
                SlotFeature.Context => v3,
                SlotFeature.Action => v4,
                _ => new Vector2(0, 0)
            };
            cache[key] = Vector2.Dot(featureScore[key], weight) / size;
        }

        //int idx = 0;
        string max_id = Normalizer.NULL_ID;
        float max_score = -1;
        Dictionary<SlotFeature, float> score = new();
        foreach (ActionTrainingSample sample in samples)
        {
            foreach (SlotFeature feature in usedFeatures)
                score[feature] = cache.GetValueOrDefault((feature, sample.Feature[feature]));
            //float actionScore = cache.GetValueOrDefault((SlotFeature.Action, sample.ActionId));
            float finalScore = score.Values.Sum();// + actionScore;

            if (finalScore > max_score)
            {
                max_id = sample.ActionId;
                max_score = finalScore;
            }

            //idx++;
        }

        return max_id;
    }*/

    /*public Dictionary<string, float> ScoreMapToScore0(Dictionary<(SlotFeature, string), Vector2> featureScore, Dictionary<string, float[]> model)
    {
        Dictionary<string, float> result = new();

        foreach (ActionTrainingSample sample in samples)
        {
            float[] weights = model[sample.ActionId];
            Vector2[] vectors = weights.ToVector2Array();

            var key = (SlotFeature.Intend, sample.Feature.Intend);
            Vector2 score = featureScore[key];
            float intendScore = Vector2.Dot(score, vectors[0]);

            key = (SlotFeature.Target, sample.Feature.Target);
            score = featureScore[key];
            float targetScore = Vector2.Dot(score, vectors[1]);

            key = (SlotFeature.Context, sample.Feature.Context);
            score = featureScore[key];
            float contextScore = Vector2.Dot(score, vectors[2]);

            key = (SlotFeature.Action, sample.ActionId);
            score = featureScore[key];
            float actionScore = Vector2.Dot(score, vectors[3]);

            float finalScore = intendScore + targetScore + contextScore + actionScore;

            result[sample.ActionId] = finalScore;
        }

        return result;
    }*/

    public Dictionary<string, float> ScoreMapToScore(Dictionary<(SlotFeature, string), Vector2> featureScore, Dictionary<string, Dictionary<SlotFeature,Vector2>> model)
    {
        Dictionary<string, float> result = new();

        foreach (ActionTrainingSample sample in samples)
        {
            Dictionary<SlotFeature, float> score = new();
           
            foreach (SlotFeature feature in usedFeatures)
            {
                var key = (feature, sample.Feature[feature]);
                score[feature] = TryGetWeight(model, key, out Vector2 w) ? Vector2.Dot(featureScore[key], w) : featureScore[key].x + featureScore[key].y;
            }
            result[sample.Feature[SlotFeature.Action]] = score.Values.Sum();
        }

        return result;
    }

    public Dictionary<string, Dictionary<SlotFeature, float>> ScoreVectorToFlatScore(Dictionary<(SlotFeature, string), Vector2> featureScore, Dictionary<string, Dictionary<SlotFeature, Vector2>> model)
    {
        Dictionary<string, Dictionary<SlotFeature, float>> result = new();

        foreach (ActionTrainingSample sample in samples)
        {
            Dictionary<SlotFeature, float> score = new();

            foreach (SlotFeature feature in usedFeatures)
            {
                var key = (feature, sample.Feature[feature]);
                score[feature] = TryGetWeight(model, key, out Vector2 w) ? Vector2.Dot(featureScore[key], w) : featureScore[key].x + featureScore[key].y;
            }
            result[sample.Feature[SlotFeature.Action]] = score;
        }

        return result;
    }

    /*public IReadOnlyList<MatchResult> Match(string currentInput, Vector2 v1, Vector2 v2, Vector2 v3, Vector2 v4, int topK = 5)
    {
        if (string.IsNullOrWhiteSpace(currentInput))
        {
            return Array.Empty<MatchResult>();
        }

        string current = currentInput.Normalize();

        List<string> grams = FeatureScorer.ExtractCharacterNGrams(current);
        Dictionary<string, int> charTf = new();
        FeatureScorer.PopulateTF(charTf, grams);
        
        string[] words = FeatureScorer.TokenizeWords(current);
        Dictionary<string, int> wordTf = new();
        FeatureScorer.PopulateTF(wordTf, words);

        (var scores, var featureScore) = slotMatcher.Match(charTf, wordTf, samples);

        List<MatchResult> results = new();
        Dictionary<(SlotFeature, string), float> cache = new();

        foreach ((var key, int size) in keyset)
        {
            Vector2 weight = key.Item1 switch
            {
                SlotFeature.Intend => v1,
                SlotFeature.Target => v2,
                SlotFeature.Context => v3,
                _ => new Vector2(0, 0)
            };
            cache[key] = Vector2.Dot(featureScore[key], weight) / size;
        }

        int idx = 0;
        foreach (ActionTrainingSample sample in samples)
        {
            float intendScore = cache.GetValueOrDefault((SlotFeature.Intend, sample.Feature.Intend));
            float targetScore = cache.GetValueOrDefault((SlotFeature.Target, sample.Feature.Target));
            float contextScore = cache.GetValueOrDefault((SlotFeature.Context, sample.Feature.Context));
            float actionScore = Vector2.Dot(scores[idx], v4) / sample.sampleCount;

            float finalScore = intendScore + targetScore + contextScore + actionScore;

            results.Add(
                new MatchResult(
                    sample.ActionId,
                    sample.Feature,
                    intendScore,
                    targetScore,
                    contextScore,
                    actionScore,
                    finalScore
                    ));

            idx++;
        }

        return results.OrderByDescending(x => x.FinalScore).Take(topK).ToList();
    }*/

    // =========================================================
    // Classify
    // =========================================================

    const float rate = 1 - 0.8235294117647059f;

    public MatchState Classify(
        IReadOnlyList<MatchResult> results)
    {
        return decision.Classify(results);
    }

    /*public void AutoFit(List<TrainingSample> trainSamples, List<TrainingSample> validationSamples, List<string> ids, Dictionary<string, int> dict)
    {
        Build(trainSamples, feature_table);
        weights = WeightOptimizer.InitialModel(Actions);
    }*/

    public void AutoFit(List<TrainingSample> trainSamples, List<TrainingSample> validationSamples, List<string> ids, Dictionary<string, int> dict)
    {
        (List<TrainingSample> dataSet, List<TrainingSample> trainSet) = trainSamples.Split(42, rate);
        Build(dataSet, feature_table);
        optimizer.OptimizeWeightsGod(trainSet, validationSamples);
    }

    /*public void LoadModel(ActionDatabase database)
    {
        Build(database);
    }*/

    public float TrainOne(
        Dictionary<(SlotFeature, string), Vector2> featureScore,
        Dictionary<string, Dictionary<SlotFeature, Vector2>> model,
        string targetActionId,
        float learningRate)
    {
        int actionCount = samples.Count;
        if (actionCount == 0)
            return 0f;

        // 1. Forward: 각 액션 점수 계산
        var logits = ScoreMapToScore(featureScore, model);
        var probabilities = Softmax(logits);

        // 2. Cross Entropy loss
        float loss = CalculateLoss(probabilities, targetActionId);

        // 3. Backpropagation + SGD
        for (int i = 0; i < actionCount; i++)
        {
            ActionTrainingSample sample = samples[i];
            string actionId = sample.Feature[SlotFeature.Action];
            float error = probabilities[actionId] - (actionId == targetActionId ? 1f : 0f);
            Dictionary<SlotFeature, Vector2> weights = model[actionId];

            Dictionary<SlotFeature, Vector2> inputs = new();

            foreach (SlotFeature feature in usedFeatures)
            {
                var key = (feature, sample.Feature[feature]);
                inputs.Add(feature, featureScore[key]);
            }

            // 각 Vector2 가중치의 두 성분을 업데이트
            foreach ((SlotFeature key, Vector2 value) in inputs)
            {
                weights.AddInto(key, error * learningRate * -value);
            }
        }

        return loss;
    }

    public (float loss, bool correct) EvaluateOne(
    Dictionary<(SlotFeature, string), Vector2> featureScore,
    Dictionary<string, Dictionary<SlotFeature, Vector2>> model,
    string targetActionId)
    {
        // 1. Forward: 각 액션 점수 계산
        var logits = ScoreMapToScore(featureScore, model);
        var probabilities = Softmax(logits);

        // 3. Cross Entropy
        float loss = CalculateLoss(probabilities, targetActionId);

        // 4. Prediction
        string predictedAction = null;
        float maxProbability = float.MinValue;

        foreach (var (actionId, probability) in probabilities)
        {
            if (probability > maxProbability)
            {
                maxProbability = probability;
                predictedAction = actionId;
            }
        }

        return (
            loss,
            predictedAction == targetActionId
        );
    }

    /*private Dictionary<string, float> Forward(
    Dictionary<(SlotFeature, string), Vector2> featureScore,
    NeuralModel model,
    ForwardCache cache)
    {
        // 1. Input 구성
        foreach (var (key, score) in featureScore)
        {
            //int count = keyset.GetValueOrDefault(key);

            //Vector2 input = score / Math.Max(count, 1);
            string inputKey = NeuralModel.MakeKey(key.Item1, key.Item2);
            cache.Inputs[inputKey] = score;
        }

        // 2. Input -> Hidden
        foreach (var (inputKey, inputValue) in cache.Inputs)
        {
            if (!model.Layer1.TryGetValue(inputKey, out var connections))
                continue;

            foreach (var (hiddenKey, weight) in connections)
            {
                cache.HiddenPre[hiddenKey] =
                    cache.HiddenPre.GetValueOrDefault(hiddenKey)
                    + inputValue * weight;
            }
        }

        // 3. Hidden Activation
        foreach (var (key, value) in cache.HiddenPre)
        {
            Vector2 activated = new(
                MathF.Tanh(value.x),
                MathF.Tanh(value.y)
            );

            cache.Hidden[key] = activated;
        }

        // 4. Hidden -> 기존 8차원 Input으로 집계
        foreach (var (key, value) in cache.Hidden)
        {
            if (!NeuralModel.TryParseKey(key, out SlotFeature feature))
                continue;

            int index = NeuralModel.GetFeatureIndex(feature) * 2;

            cache.OutputInput[index] += value.x;
            cache.OutputInput[index + 1] += value.y;
        }

        // 5. Layer 2 -> Action Logits
        Dictionary<string, float> logits = new();

        foreach (var (actionId, weights) in model.Layer2)
        {
            if (weights.Length != 8)
                throw new ArgumentException("Layer2 weights must have 8 elements.");

            float logit = 0f;

            for (int i = 0; i < 8; i++)
                logit += weights[i] * cache.OutputInput[i];

            logits[actionId] = logit;
        }

        return logits;
    }*/


    /*private Dictionary<string, float> Forward(
        Dictionary<(SlotFeature, string), Vector2> featureScore,
        NeuralModel model,
        ForwardCache cache)
    {
        Dictionary<string, float> logits = new();

        foreach (string inputClass in Actions)
        {
            if (inputClass == null || !model.Layer1.TryGetValue(inputClass, out var layer1))
            {
                logits[inputClass] = 0f;
                continue;
            }

            // 1. Input -> Hidden
            // 2. Hidden Activation
            var localHidden = new Dictionary<string, float>();
            cache.hidden[inputClass] = localHidden;
            foreach (var (key, value) in layer1)
            {
                localHidden[key] = MathF.Tanh(value);
            }

            // 3. Hidden -> 8차원 집계
            var localOutPutWeights = new Dictionary<(SlotFeature, string), Vector2>();
            cache.outputWeights[inputClass] = localOutPutWeights;
            foreach (var (key, value) in localHidden)
            {
                if (model.Layer2.TryGetValue(key, out float[] weights))
                {
                    Vector2[] result = weights.ToVector2Array();

                    if (result.Length < 4)
                        continue;

                    localOutPutWeights.AddInto((SlotFeature.Action, key), result[3] * value);
                    if (feature_table.TryGetValue(key, out Dictionary<SlotFeature, string> feature))
                    {
                        localOutPutWeights.AddInto((SlotFeature.Intend, feature.Intend), result[0] * value);
                        localOutPutWeights.AddInto((SlotFeature.Target, feature.Target), result[1] * value);
                        localOutPutWeights.AddInto((SlotFeature.Context, feature.Context), result[2] * value);
                    }
                }
            }

            // 4. Layer2 -> Output
            float logit = 0;
            foreach (var (pair, vector) in featureScore)
            {
                if (localOutPutWeights.TryGetValue(pair, out Vector2 vector2))
                    logit += Vector2.Dot(vector2, vector);
            }
            logits[inputClass] = logit;
        }

        return logits;
    }

    private float Backward(
        Dictionary<(SlotFeature, string), Vector2> featureScore,
        NeuralModel model,
        ForwardCache cache,
        Dictionary<string, float> logits,
        string targetAction,
        float learningRate)
    {
        // 1. Softmax
        float maxLogit = logits.Values.Max();

        var exp = logits.ToDictionary(
            x => x.Key,
            x => MathF.Exp(x.Value - maxLogit));

        float sum = exp.Values.Sum();

        var probabilities = exp.ToDictionary(
            x => x.Key,
            x => x.Value / sum);

        // 2. Cross Entropy
        if (!probabilities.TryGetValue(targetAction, out float targetProbability))
            throw new ArgumentException("Target action not found.");

        float loss = -MathF.Log(MathF.Max(targetProbability, 1e-7f));

        // 3. Logit Gradient
        var delta = probabilities.ToDictionary(
            x => x.Key,
            x => x.Value - (x.Key == targetAction ? 1f : 0f));

        // 4. Gradients
        var layer2Gradients = new Dictionary<string, float[]>();

        var hiddenGradients =
            new Dictionary<(string Action, string Key), float>();

        foreach (var action in Actions)
        {
            if (action == null ||
                !model.Layer1.TryGetValue(action, out var layer1))
                continue;

            foreach (var (key, value) in layer1)
            {
                float hidden = cache.hidden[action][key];

                if (!model.Layer2.TryGetValue(key, out var weights))
                    continue;

                if (!layer2Gradients.TryGetValue(key, out var gradients))
                {
                    gradients = new float[weights.Length];
                    layer2Gradients[key] = gradients;
                }

                float hiddenGradient = 0f;

                foreach (var (pair, vector) in featureScore)
                {
                    if (!cache.outputWeights[action].ContainsKey(pair))
                        continue;

                    int index = pair.Item1 switch
                    {
                        SlotFeature.Intend => 0,
                        SlotFeature.Target => 1,
                        SlotFeature.Context => 2,
                        SlotFeature.Action => 3,
                        _ => -1
                    };

                    if (index < 0 || weights.Length < index * 2 + 2)
                        continue;

                    float d = delta[action];

                    // Layer2 Gradient
                    gradients[index * 2] +=
                        d * hidden * vector.x;

                    gradients[index * 2 + 1] +=
                        d * hidden * vector.y;

                    // Hidden Gradient
                    hiddenGradient += d *
                        (weights[index * 2] * vector.x +
                         weights[index * 2 + 1] * vector.y);
                }

                // Tanh derivative
                hiddenGradients[(action, key)] =
                    hiddenGradient * (1f - hidden * hidden);
            }
        }

        // 5. Layer2 Update
        foreach (var (key, gradients) in layer2Gradients)
        {
            var weights = model.Layer2[key];

            for (int i = 0; i < weights.Length; i++)
                weights[i] -= learningRate * gradients[i];
        }

        // 6. Layer1 Update
        foreach (var action in Actions)
        {
            if (action == null ||
                !model.Layer1.TryGetValue(action, out var layer1))
                continue;

            foreach (var key in layer1.Keys.ToArray())
            {
                if (hiddenGradients.TryGetValue(
                    (action, key), out float gradient))
                {
                    layer1[key] -= learningRate * gradient;
                }
            }
        }

        return loss;
    }*/

    /*public float TrainOne(
    Dictionary<(SlotFeature, string), Vector2> featureScore,
    NeuralModel model,
    string targetActionId,
    float learningRate)
    {
        // 1. Forward
        ForwardCache cache = new();
        var logits = Forward(featureScore, model, cache);
        return Backward(featureScore, model, cache, logits, targetActionId, learningRate);
    }*/

    public static Dictionary<string, float> SoftmaxSum(
    Dictionary<string, Vector2> logits)
    {
        var probabilities = new Dictionary<string, float>();

        if (logits.Count == 0)
            return probabilities;

        // 1. 각 Vector2를 합산하고 최대값 계산
        var sums = logits.ToDictionary(
            kv => kv.Key,
            kv => kv.Value.x + kv.Value.y
        );

        float max = sums.Values.Max();

        // 2. 지수 계산 및 합산
        float total = 0f;

        foreach (var (key, value) in sums)
        {
            float exp = MathF.Exp(value - max);
            probabilities[key] = exp;
            total += exp;
        }

        // 3. 정규화
        foreach (string key in probabilities.Keys.ToArray())
        {
            probabilities[key] /= total;
        }

        return probabilities;
    }

    public static Dictionary<string, Vector2> Softmax(
    Dictionary<string, Vector2> logits)
    {
        var probabilities = new Dictionary<string, Vector2>();

        if (logits.Count == 0)
            return probabilities;

        float maxX = logits.Values.Max(v => v.x);
        float maxY = logits.Values.Max(v => v.y);

        float sumX = 0f;
        float sumY = 0f;

        foreach (var (key, logit) in logits)
        {
            float expX = MathF.Exp(logit.x - maxX);
            float expY = MathF.Exp(logit.y - maxY);

            probabilities[key] = new Vector2(expX, expY);

            sumX += expX;
            sumY += expY;
        }

        foreach (string key in probabilities.Keys.ToArray())
        {
            Vector2 p = probabilities[key];

            probabilities[key] = new Vector2(
                p.x / sumX,
                p.y / sumY
            );
        }

        return probabilities;
    }

    public static Dictionary<string, float> Softmax(
    Dictionary<string, float> logits)
    {
        var probabilities = new Dictionary<string, float>();

        if (logits.Count == 0)
            return probabilities;

        float maxLogit = logits.Values.Max();
        float sumExp = 0f;

        foreach (var (actionId, logit) in logits)
        {
            float exp = MathF.Exp(logit - maxLogit);
            probabilities[actionId] = exp;
            sumExp += exp;
        }

        foreach (string actionId in probabilities.Keys.ToArray())
            probabilities[actionId] /= sumExp;

        return probabilities;
    }

    private float CalculateLoss(
    Dictionary<string, float> probabilities,
    string targetActionId)
    {
        if (!probabilities.TryGetValue(targetActionId, out float probability))
            throw new ArgumentException(
                "Target action is not present in candidates.",
                nameof(targetActionId));

        return -MathF.Log(MathF.Max(probability, 1e-7f));
    }

    

    /*public TestResult Test(List<TrainingSample> testSamples)
    {
        TestResult result = new();

        if (testSamples == null || testSamples.Count == 0)
            return result;

        double totalLoss = 0;

        foreach (TrainingSample sample in testSamples)
        {
            // 실제 정답
            string targetActionId = sample.Action;

            // 예측
            var (predictedId, _, _) = Predict(sample.Text);

            result.TotalSamples++;

            if (predictedId == targetActionId)
            {
                result.CorrectPredictions++;
            }
            else
            {
                result.IncorrectPredictions++;
            }

            // 정답 액션의 점수로 Cross Entropy를 계산할 수 있도록
            // 전체 액션의 점수를 가져온다.
            var matches = Match(
                sample.Text,
                weights.ToVector2Array()[0],
                weights.ToVector2Array()[1],
                weights.ToVector2Array()[2],
                weights.ToVector2Array()[3],
                samples.Count);

            if (matches.Count > 0)
            {
                float maxScore = matches.Max(x => x.FinalScore);

                float sumExp = 0;
                foreach (var match in matches)
                    sumExp += MathF.Exp(match.FinalScore - maxScore);

                var targetMatch = matches.FirstOrDefault(
                    x => x.ActionId == targetActionId);

                if (targetMatch != null)
                {
                    double logSumExp =
                        maxScore + Math.Log(sumExp);

                    totalLoss += logSumExp - targetMatch.FinalScore;
                }
                else
                {
                    // 정답 액션이 모델 후보에 없는 경우
                    totalLoss += -Math.Log(1e-7);
                }
            }
        }

        result.Accuracy =
            result.TotalSamples > 0
                ? (double)result.CorrectPredictions / result.TotalSamples
                : 0;

        result.AverageLoss =
            result.TotalSamples > 0
                ? totalLoss / result.TotalSamples
                : 0;

        return result;
    }*/

    private Dictionary<string, float> CalculateScore(string input, Func<Dictionary<string, int>, Dictionary<string, int>, List<ActionTrainingSample>, Dictionary<(SlotFeature, string), Vector2>> matcher)
    {
        if (string.IsNullOrWhiteSpace(input))
            return new Dictionary<string, float>();

        if (model == null || model.Count == 0)
            throw new InvalidOperationException(
                "Model weights have not been initialized.");

        string normalized = input.Normalize();

        var grams = FeatureScorer.ExtractCharacterNGrams(normalized);
        Dictionary<string, int> charTf = new();
        FeatureScorer.PopulateTF(charTf, grams);

        var words = FeatureScorer.TokenizeWords(normalized);
        Dictionary<string, int> wordTf = new();
        FeatureScorer.PopulateTF(wordTf, words);

        var featureScore = matcher(charTf, wordTf, samples);

        return ScoreMapToScore(featureScore, model);
    }

    private Dictionary<string, Dictionary<SlotFeature, float>> CalculateScores(string input, Func<Dictionary<string, int>, Dictionary<string, int>, List<ActionTrainingSample>, Dictionary<(SlotFeature, string), Vector2>> matcher)
    {
        if (string.IsNullOrWhiteSpace(input))
            return new Dictionary<string, Dictionary<SlotFeature, float>>();

        if (model == null || model.Count == 0)
            throw new InvalidOperationException(
                "Model weights have not been initialized.");

        string normalized = input.Normalize();

        var grams = FeatureScorer.ExtractCharacterNGrams(normalized);
        Dictionary<string, int> charTf = new();
        FeatureScorer.PopulateTF(charTf, grams);

        var words = FeatureScorer.TokenizeWords(normalized);
        Dictionary<string, int> wordTf = new();
        FeatureScorer.PopulateTF(wordTf, words);

        var featureScore = matcher(charTf, wordTf, samples);

        return ScoreVectorToFlatScore(featureScore, model);
    }

    public (string, string[], double) Predict(
    string input,
    int top = 5)
    {
        var stopwatch = Stopwatch.StartNew();

        var scores = CalculateScores(input, slotMatcher.Match5);

        stopwatch.Stop();

        if (scores.Count == 0)
        {
            return (
                Normalizer.NULL_ID,
                Array.Empty<string>(),
                stopwatch.Elapsed.TotalMilliseconds);
        }

        var ranked = scores
            .OrderByDescending(x => x.Value.Values.Sum())
            .Take(Math.Max(1, top))
            .Select(x => new MatchResult(
                x.Key,
                samples.First(s => s.Feature[SlotFeature.Action] == x.Key).Feature,
                x.Value,
                x.Value.Values.Sum()))
            .ToList();

        return (
            ranked[0].ActionId,
            ranked.Select(x => x.ToString()).ToArray(),
            stopwatch.Elapsed.TotalMilliseconds);
    }

    public TestResult Test(List<TrainingSample> testSamples)
    {
        TestResult result = new();

        if (testSamples == null || testSamples.Count == 0)
            return result;

        double totalLoss = 0;

        foreach (TrainingSample sample in testSamples)
        {
            Dictionary<string, float> logits = CalculateScore(sample.Text, slotMatcher.Match5);

            if (logits.Count == 0)
                continue;

            result.TotalSamples++;

            string predictedId = logits.OrderByDescending(x => x.Value).First().Key;

            if (predictedId == sample.Action)
                result.CorrectPredictions++;
            else
                result.IncorrectPredictions++;

            // 전체 액션 점수로 안정적인 Cross Entropy 계산
            float maxLogit = logits.Values.Max();
            double sumExp = 0;

            foreach (float logit in logits.Values)
                sumExp += Math.Exp(logit - maxLogit);

            if (logits.TryGetValue(sample.Action, out float targetLogit))
            {
                totalLoss += Math.Log(sumExp) + maxLogit - targetLogit;
            }
            else
            {
                totalLoss += -Math.Log(1e-7);
            }
        }

        if (result.TotalSamples > 0)
        {
            result.Accuracy = (double)result.CorrectPredictions / result.TotalSamples;

            result.AverageLoss = totalLoss / result.TotalSamples;
        }

        return result;
    }

    /*public TestResult Test(List<TrainingSample> testSamples)
    {
        TestResult result = new();

        if (testSamples == null || testSamples.Count == 0)
            return result;

        foreach (TrainingSample sample in testSamples)
        {
            Dictionary<string, Dictionary<SlotFeature, float>> logits = CalculateScores(sample.Text, slotMatcher.Match5);

            if (logits.Count == 0)
                continue;

            result.TotalSamples++;

            string predictedId = logits.OrderByDescending(x => x.Value).First().Key;

            if (predictedId == sample.Action)
                result.CorrectPredictions++;
            else
                result.IncorrectPredictions++;
        }

        if (result.TotalSamples > 0)
        {
            result.Accuracy = (double)result.CorrectPredictions / result.TotalSamples;
        }

        return result;
    }*/

    /*public TestResult Test(List<TrainingSample> testSamples)
    {
        TestResult result = new();

        if (testSamples == null || testSamples.Count == 0)
            return result;

        double totalLoss = 0;

        foreach (TrainingSample sample in testSamples)
        {
            string normalized = sample.Text.Normalize();

            var grams = FeatureScorer.ExtractCharacterNGrams(normalized);
            Dictionary<string, int> charTf = new();
            FeatureScorer.PopulateTF(charTf, grams);

            var words = FeatureScorer.TokenizeWords(normalized);
            Dictionary<string, int> wordTf = new();
            FeatureScorer.PopulateTF(wordTf, words);

            // 1. Feature 추출
            var featureScore = slotMatcher.Match2(
                charTf,
                wordTf,
                samples
            );

            // 2. Forward
            ForwardCache cache = new();

            Dictionary<string, float> logits = Forward(
                featureScore,
                model,
                cache
            );

            if (logits.Count == 0)
                continue;

            result.TotalSamples++;

            // 3. Prediction
            string predictedId = logits
                .OrderByDescending(x => x.Value)
                .First().Key;

            if (predictedId == sample.Action)
                result.CorrectPredictions++;
            else
                result.IncorrectPredictions++;

            // 4. Stable Cross Entropy
            float maxLogit = logits.Values.Max();

            double sumExp = 0;

            foreach (float logit in logits.Values)
                sumExp += Math.Exp(logit - maxLogit);

            if (logits.TryGetValue(sample.Action, out float targetLogit))
            {
                totalLoss +=
                    Math.Log(sumExp) + maxLogit - targetLogit;
            }
            else
            {
                totalLoss += -Math.Log(1e-7);
            }
        }

        // 5. Metrics
        if (result.TotalSamples > 0)
        {
            result.Accuracy =
                (double)result.CorrectPredictions / result.TotalSamples;

            result.AverageLoss =
                totalLoss / result.TotalSamples;
        }

        return result;
    }*/

    /*public EvaluationResult Test2(List<TrainingSample> testSamples)
    {
        EvaluationResult eval = new();

        foreach (var sample in testSamples)
        {
            string current = sample.Text.Normalize();

            List<string> grams = FeatureScorer.ExtractCharacterNGrams(current);

            Dictionary<string, int> charTf = new();
            FeatureScorer.PopulateTF(charTf, grams);

            string[] words = FeatureScorer.TokenizeWords(current);

            Dictionary<string, int> wordTf = new();
            FeatureScorer.PopulateTF(wordTf, words);

            var featureScore = slotMatcher.Match4(charTf, wordTf, samples);

            var result = slotMatcher.GetBestMatch(featureScore);

            if (!feature_table.TryGetValue(sample.Action, out var truth))
                continue;

            // 실제 정답
            string trueIntend = truth.Intend;
            string trueTarget = truth.Target;
            string trueContext = truth.Context;
            string trueAction = sample.Action;

            // 예측 결과
            string bestIntend = result[SlotFeature.Intend].Item1;
            string bestTarget = result[SlotFeature.Target].Item1;
            string bestContext = result[SlotFeature.Context].Item1;
            string bestAction = result[SlotFeature.Action].Item1;

            // 평가
            eval.Add(SlotFeature.Intend, trueIntend, bestIntend);
            eval.Add(SlotFeature.Target, trueTarget, bestTarget);
            eval.Add(SlotFeature.Context, trueContext, bestContext);
            eval.Add(SlotFeature.Action, trueAction, bestAction);
        }

        return eval;
    }*/

    public void PrintTopConfusions(
        EvaluationResult eval,
        SlotFeature feature)
    {
        var matrix = eval.ConfusionMatrices[feature];

        var confusions = matrix
            .SelectMany(actual => actual.Value
                .Where(predicted => actual.Key != predicted.Key)
                .Select(predicted => new
                {
                    Actual = actual.Key,
                    Predicted = predicted.Key,
                    Count = predicted.Value
                }))
            .OrderByDescending(x => x.Count)
            .ThenBy(x => x.Actual)
            .Take(10)
            .ToList();

        UnityEngine.Debug.Log($"\n===== {feature} Top Confusions =====");

        if (confusions.Count == 0)
        {
            UnityEngine.Debug.Log("No Confusions!");
            return;
        }

        foreach (var item in confusions)
        {
            UnityEngine.Debug.Log(
                $"{item.Actual} -> {item.Predicted} : {item.Count}");
        }

        UnityEngine.Debug.Log($"Accuracy: {eval.GetAccuracy(feature):P2}");
    }
}

public class EvaluationResult
{
    public Dictionary<SlotFeature, int> Total { get; } = new();

    public Dictionary<SlotFeature, int> Correct { get; } = new();

    // [실제 정답][예측 결과] = 횟수
    public Dictionary<SlotFeature, Dictionary<string, Dictionary<string, int>>>
        ConfusionMatrices
    { get; } = new();

    public void Add(
        SlotFeature feature,
        string actual,
        string predicted)
    {
        Total.AddInto(feature, 1);

        if (actual == predicted)
        {
            Correct[feature] = Correct.GetValueOrDefault(feature) + 1;
        }

        if (!ConfusionMatrices.ContainsKey(feature))
            ConfusionMatrices[feature] = new();

        var matrix = ConfusionMatrices[feature];

        if (!matrix.ContainsKey(actual))
            matrix[actual] = new();

        matrix[actual][predicted] =
            matrix[actual].GetValueOrDefault(predicted) + 1;
    }

    public double GetAccuracy(SlotFeature feature)
    {
        return Total[feature] == 0 ? 0 : (double)Correct.GetValueOrDefault(feature) / Total[feature];
    }
}