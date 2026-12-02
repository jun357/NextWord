using NaturalLanguageActionClassifier;
using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using UnityEngine;
using System.Threading.Tasks;
using System.Linq;

public class ForwardCache
{
    //public string inputClass;
    //public Dictionary<(SlotFeature, string), Vector2> inputScores = new();

    //public Dictionary<string, float> hiddenPre = new();
    //public Dictionary<string, Vector2> HiddenPre = new();
    public Dictionary<string, Dictionary<string, float>> hidden = new();

    //public Dictionary<string, Vector2[]> output = new();
    public Dictionary<string, Dictionary<(SlotFeature, string), Vector2>> outputWeights = new();

    //public float[] OutputInput = new float[8];
}

[Serializable]
public class NeuralModel
{
    // Input Feature -> Hidden Feature -> Weight
    public Dictionary<string, Dictionary<string, float>> Layer1 = new();
    public const float Layer1Default = 0; 

    // ActionId -> 8 weights (기존 구조)
    public Dictionary<string, float[]> Layer2 = new();
    public const float Layer2Default = 1;

    public void AddConnection(
    string input,
    string hidden,
    float weight = 0f)
    {
        if (!Layer1.TryGetValue(input, out var connections))
        {
            connections = new Dictionary<string, float>();
            Layer1[input] = connections;
        }

        connections[hidden] = weight;
    }

    public static string MakeKey(SlotFeature feature, string value)
    {
        return $"{feature}|{value}";
    }

    public static bool TryParseKey(string key, out SlotFeature feature)
    {
        int separator = key.IndexOf('|');

        if (separator < 0)
        {
            feature = default;
            return false;
        }

        return Enum.TryParse(
            key.Substring(0, separator),
            out feature
        );
    }

    public static int GetFeatureIndex(SlotFeature feature)
    {
        return feature switch
        {
            SlotFeature.Intend => 0,
            SlotFeature.Target => 1,
            SlotFeature.Context => 2,
            SlotFeature.Action => 3,
            _ => throw new ArgumentException("Unknown feature")
        };
    }

    public NeuralModel CloneModel()
    {
        NeuralModel clone = new();

        // Layer 1 복사
        foreach (var (input, connections) in Layer1)
        {
            clone.Layer1[input] = new Dictionary<string, float>(connections);
        }

        // Layer 2 복사
        foreach (var (actionId, weights) in Layer2)
        {
            clone.Layer2[actionId] = (float[])weights.Clone();
        }

        return clone;
    }
}

public class WeightOptimizer : MonoBehaviour
{
    [SerializeField] private StatisticalMatcher matcher;

    public static Vector2 oneVector2 = new Vector2(1, 1);

    public static Vector2 RandomVector2()
    {
        return new Vector2(UnityEngine.Random.Range(1f, 3.0f), UnityEngine.Random.Range(1f, 3.0f));
    }

    public static float TriplePower(float f)
    {
        return f * f * 100 * 16;
    }

    /*public static NeuralModel InitialModel(IEnumerable<string> actions, Dictionary<string, StatisticalFeature> feature_table)
    {
        NeuralModel model = new();

        foreach (string actionId in actions)
        {
            model.Layer1[$"{SlotFeature.Action}|{actionId}"] = new()
            {
                { $"{SlotFeature.Action}|{actionId}", 1 }
            };

            if (!feature_table.TryGetValue(actionId, out StatisticalFeature feature))
                continue;

            model.Layer1[$"{SlotFeature.Intend}|{feature.Intend}"] = new()
            {
                { $"{SlotFeature.Intend}|{feature.Intend}", 1 }
            };

            model.Layer1[$"{SlotFeature.Target}|{feature.Target}"] = new()
            {
                { $"{SlotFeature.Target}|{feature.Target}", 1 }
            };

            model.Layer1[$"{SlotFeature.Context}|{feature.Context}"] = new()
            {
                { $"{SlotFeature.Context}|{feature.Context}", 1 }
            };
        }

        return model;
    }*/

    /*public static NeuralModel InitialModel(IEnumerable<string> actions)
    {
        NeuralModel model = new();
        Dictionary<string, float> original = new();
        foreach (string actionId in actions)
        {
            original[actionId] = 0;
        }

        foreach (string actionId in actions)
        {
            model.Layer1[actionId] = new(original)
            {
                [actionId] = 1f
            };

            // Layer2: 기존 8개 가중치
            model.Layer2[actionId] = Enumerable.Repeat(
                NeuralModel.Layer2Default, 8
            ).ToArray();
        }

        return model;
    }*/

    private static void AddDefaultConnection(
    NeuralModel model,
    string key)
    {
        if (!model.Layer1.TryGetValue(key, out var connections))
        {
            connections = new Dictionary<string, float>();
            model.Layer1[key] = connections;
        }

        connections.TryAdd(key, 1f);
    }

    /*public static NeuralModel InitialModel(IEnumerable<string> actions, Dictionary<string, StatisticalFeature> feature_table)
    {
        NeuralModel model = new();
        StatisticalFeature feature;

        foreach (string actionId in actions)
        {
            var zeros = new Dictionary<string, float>();

            foreach (string actionId2 in actions)
            {
                if (!feature_table.TryGetValue(actionId2, out feature))
                    continue;

                zeros[$"{SlotFeature.Intend}|{feature.Intend}"] = 0;
                zeros[$"{SlotFeature.Target}|{feature.Target}"] = 0;
                zeros[$"{SlotFeature.Context}|{feature.Context}"] = 0;
                zeros[$"{SlotFeature.Action}|{actionId2}"] = 0;
            }

            if (!feature_table.TryGetValue(actionId, out feature))
                continue;

            zeros[$"{SlotFeature.Intend}|{feature.Intend}"] = 1;
            zeros[$"{SlotFeature.Target}|{feature.Target}"] = 1;
            zeros[$"{SlotFeature.Context}|{feature.Context}"] = 1;
            zeros[$"{SlotFeature.Action}|{actionId}"] = 1;

            model.Layer1[$"{SlotFeature.Intend}|{actionId}"] = zeros;

            model.Layer2[$"{SlotFeature.Intend}|{feature.Intend}"] = new float[] { 1, 1, 1, 1, 1, 1, 1, 1 };
            model.Layer2[$"{SlotFeature.Target}|{feature.Target}"] = new float[] { 1, 1, 1, 1, 1, 1, 1, 1 };
            model.Layer2[$"{SlotFeature.Context}|{feature.Context}"] = new float[] { 1, 1, 1, 1, 1, 1, 1, 1 };
            model.Layer2[$"{SlotFeature.Action}|{actionId}"] = new float[] { 1, 1, 1, 1, 1, 1, 1, 1 };
        }

        return model;
    }*/

    public static Dictionary<string, Dictionary<SlotFeature, Vector2>> InitialModel(IEnumerable<string> actions, SlotFeature[] features)
    {
        var model = new Dictionary<string, Dictionary<SlotFeature, Vector2>>();
        foreach (string action in actions)
        {
            Dictionary<SlotFeature, Vector2> medium = new();
            foreach (SlotFeature feature in features)
            {
                medium[feature] = Vector2.one;
            }
            model[action] = medium;
        }
        return model;
    }

    /*public static Dictionary<string, float[]> InitialModel(IEnumerable<string> actions, bool mask_intend = false, bool mask_target = false, bool mask_context = false, bool mask_action = false)
    {
        var model = new Dictionary<string, float[]>();
        foreach (string action in actions)
        {
            model[action] = new float[8];
            if (!mask_intend)
                (model[action][0], model[action][1]) = (1, 1);
            if (!mask_target)
                (model[action][2], model[action][3]) = (1, 1);
            if (!mask_context)
                (model[action][4], model[action][5]) = (1, 1);
            if (!mask_action)
                (model[action][6], model[action][7]) = (1, 1);
            if (!mask_intend)
                (model[action][0], model[action][1]) = (TriplePower(0.068f), TriplePower(0.068f));
            if (!mask_target)
                (model[action][2], model[action][3]) = (TriplePower(0.1055f), TriplePower(0.1055f));
            if (!mask_context)
                (model[action][4], model[action][5]) = (TriplePower(0.0662f), TriplePower(0.0662f));
            if (!mask_action)
                (model[action][6], model[action][7]) = (TriplePower(0.1629f), TriplePower(0.1629f));
        }
        return model;
    }*/

    /*public void OptimizeWeightsHacker(List<TrainingSample> trainingSet, List<TrainingSample> validationSet)
    {
        Debug.Log(trainingSet.Count);
        Debug.Log(validationSet.Count);

        //var model = InitialModel(matcher.Actions);
        var model = InitialModel(matcher.Actions);

        var trainCache = new List<(
            Dictionary<(SlotFeature, string), Vector2>,
            string)>();

        var validationCache = new List<(
            Dictionary<(SlotFeature, string), Vector2>,
            string)>();

        foreach (var entry in trainingSet)
        {
            var featureScore = matcher.TextToScoreMap(entry.Text);

            trainCache.Add((featureScore, entry.Action));
        }

        foreach (var entry in validationSet)
        {
            var featureScore = matcher.TextToScoreMap(entry.Text);

            validationCache.Add((featureScore, entry.Action));
        }

        const int epochs = 150;
        const int evalInterval = 15;
        const float learningRate = 0.15f;

        float bestValidationLoss = float.PositiveInfinity;
        Dictionary<string, float[]> bestModel = null;

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            // Training
            float trainLoss = 0f;

            foreach (var (featureScore, id) in trainCache)
            {
                trainLoss += matcher.TrainOne(featureScore, model, id, learningRate);
            }

            // Validation: 지정된 간격으로만 실행
            if (epoch % evalInterval != 0 && epoch != epochs)
                continue;

            float validationLoss = 0f;
            int correctCount = 0;

            foreach (var (featureScore, id) in validationCache)
            {
                (float loss, bool correct) = matcher.EvaluateOne(featureScore, model, id);
                validationLoss += loss;

                if (correct)
                    correctCount++;
            }

            float avgTrainLoss = trainCache.Count > 0
                ? trainLoss / trainCache.Count
                : 0f;

            float avgValidationLoss = validationCache.Count > 0
                ? validationLoss / validationCache.Count
                : 0f;

            float accuracy = validationCache.Count > 0 ? (float)correctCount / validationCache.Count : 0f;

            Debug.Log(
                $"Epoch {epoch} | " +
                $"Train Loss: {avgTrainLoss:F4} | " +
                $"Validation Loss: {avgValidationLoss:F4} | "
                + $"Validation Accuracy: {accuracy:P2}"
                );

            if (avgValidationLoss < bestValidationLoss)
            {
                bestValidationLoss = avgValidationLoss;

                bestModel = model.ToDictionary(
                    pair => pair.Key,
                    pair => (float[])pair.Value.Clone());
            }
        }

        if (bestModel != null)
        {
            // 실제 모델 저장소에도 반영해야 함
            model = bestModel;
            matcher.weights = bestModel;
            SaveModel(bestModel);
        }
    }*/

    public void OptimizeWeightsGod(List<TrainingSample> trainingSet, List<TrainingSample> validationSet)
    {
        Debug.Log(trainingSet.Count);
        Debug.Log(validationSet.Count);

        var model = InitialModel(matcher.Actions, matcher.usedFeatures);
        var trainCache = new List<(Dictionary<(SlotFeature, string), Vector2>, string)>();
        var validationCache = new List<(Dictionary<(SlotFeature, string), Vector2>, string)>();

        foreach (var entry in trainingSet)
        {
            var featureScore = matcher.TextToScoreMap(entry.Text);

            trainCache.Add((featureScore, entry.Action));
        }

        foreach (var entry in validationSet)
        {
            var featureScore = matcher.TextToScoreMap(entry.Text);

            validationCache.Add((featureScore, entry.Action));
        }

        /*const int epochs = 150;
        const int evalInterval = 30;
        const float learningRate = 0.15f;*/

        const int epochs = 50;
        const int evalInterval = 10;
        const float learningRate = 0.05f;

        float bestValidationLoss = float.PositiveInfinity;
        Dictionary<string, Dictionary<SlotFeature, Vector2>> bestModel = null;

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            // Training
            float trainLoss = 0f;

            foreach (var (featureScore, id) in trainCache)
            {
                trainLoss += matcher.TrainOne(featureScore, model, id, learningRate);
            }

            // Validation: 지정된 간격으로만 실행
            if (epoch % evalInterval != 0 && epoch != epochs)
                continue;

            float validationLoss = 0f;
            int correctCount = 0;

            foreach (var (featureScore, id) in validationCache)
            {
                (float loss, bool correct) = matcher.EvaluateOne(featureScore, model, id);
                validationLoss += loss;

                if (correct)
                    correctCount++;
            }

            float avgTrainLoss = trainCache.Count > 0
                ? trainLoss / trainCache.Count
                : 0f;

            float avgValidationLoss = validationCache.Count > 0
                ? validationLoss / validationCache.Count
                : 0f;

            float accuracy = validationCache.Count > 0 ? (float)correctCount / validationCache.Count : 0f;

            Debug.Log(
                $"Epoch {epoch} | " +
                $"Train Loss: {avgTrainLoss:F4} | " +
                $"Validation Loss: {avgValidationLoss:F4} | "
                + $"Validation Accuracy: {accuracy:P2}"
                );

            if (avgValidationLoss < bestValidationLoss)
            {
                bestValidationLoss = avgValidationLoss;
                bestModel = new(model);
            }
        }

        if (bestModel != null)
        {
            // 실제 모델 저장소에도 반영해야 함
            //model = bestModel;
            matcher.model = bestModel;
            //SaveModel(bestModel);
        }
    }

    /*public void OptimizeWeightsHacker(List<TrainingSample> trainingSet, List<TrainingSample> validationSet)
    {
        var model = new Dictionary<string, float[]>();

        var cache = new List<(Vector2[], Dictionary<(SlotFeature, string), Vector2>, string)>();
        foreach (var entry in trainingSet)
        {
            (var scores, var featureScore) = matcher.TextToScoreMap(entry.Text);
            cache.Add((scores, featureScore, entry.Action));
        }

        for (int epoch = 0; epoch < 500; epoch++)
        {
            float totalLoss = 0f;

            foreach ((var scores, var featureScore, string id) in cache)
            {
                totalLoss += matcher.TrainOne(
                    scores,
                    featureScore,
                    model,
                    id,
                    learningRate: 0.01f);
            }

            if (epoch % 100 == 0)
                Debug.Log($"Epoch {epoch}, Loss: {totalLoss}");
        }
    }*/

    /*public void OptimizeWeightsPro(List<TrainingSample> validationDataset, List<(Vector2, Vector2, Vector2, Vector2)> weights = null)
    {
        if (weights == null)
        {
            weights = new()
            {
                (oneVector2, oneVector2, oneVector2, oneVector2)
            };
            for (int i = 0; i < 0; i++)
                weights.Add((RandomVector2(), RandomVector2(), RandomVector2(), RandomVector2()));
        }

        var cache = new List<(Vector2[], Dictionary<(SlotFeature, string), Vector2>, string)>();
        foreach (var data in validationDataset)
        {
            (var scores, var featureScore) = matcher.TextToScoreMap(data.Text);
            cache.Add((scores, featureScore, data.Action));
        }

        var best_loss = 1f;
        var best_weight = (new Vector2(), new Vector2(), new Vector2(), new Vector2());
        foreach ((var w1, var w2, var w3, var w4) in weights)
        {
            int errorCount = 0;
            foreach ((var scores, var featureScore, string id) in cache)
            {
                string answer = matcher.ScoreMapToScore(scores, featureScore, w1, w2, w3, w4);
                if (answer != id)
                    errorCount++;
            }

            float loss = (float)errorCount / validationDataset.Count;
            if (loss < best_loss)
            {
                best_loss = loss;
                best_weight = (w1, w2, w3, w4);
            }
        }

        Debug.Log(
            $"Optimization Finished! " +
            $"Best Loss: {best_loss:F3} | " +
            $"Intend: {best_weight.Item1}, " +
            $"Target: {best_weight.Item2}, " +
            $"Context: {best_weight.Item3}, " +
            $"Action: {best_weight.Item4}"
        );

        matcher.weights = best_weight.Flatten();
    }*/

    /*public void OptimizeWeights(List<TrainingSample> validationDataset)
    {
        const int iterations = 500;

        // 1. 메인 스레드에서 가중치 조합 미리 생성
        var weights = new Vector2[iterations, 4];

        for (int i = 0; i < iterations; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                weights[i,j] = new (UnityEngine.Random.Range(0.5f, 5.0f), UnityEngine.Random.Range(0.5f, 5.0f));
            }
        }

        // 2. CPU 코어 수를 고려해 작업 분배
        int workerCount = Math.Min(
            Environment.ProcessorCount,
            iterations
        );

        var localBestLoss = new float[workerCount];
        var localBestWeights = new Vector2[workerCount, 4];

        for (int k = 0; k < workerCount; k++)
        {
            localBestLoss[k] = float.MaxValue;
            for (int j = 0; j < 4; j++)
            {
                localBestWeights[k,j] = new(1f, 1f);
            }
        }

        // 3. 각 작업자가 독립적으로 최적값 탐색
        Parallel.For(0, workerCount, worker =>
        {
            float bestLoss = float.MaxValue;
            var bestWeight = new Vector2[4];
            for (int j = 0; j < 4; j++)
            {
                bestWeight[j] = new(1f, 1f);
            }

            // 각 작업자가 담당할 구간
            int start = worker * iterations / workerCount;
            int end = (worker + 1) * iterations / workerCount;

            for (int i = start; i < end; i++)
            {
                Vector2 w1 = weights[worker, 0];
                Vector2 w2 = weights[worker, 1];
                Vector2 w3 = weights[worker, 2];
                Vector2 w4 = weights[worker, 3];

                float loss = EvaluateLoss(validationDataset, w1,w2, w3, w4);

                if (loss < bestLoss)
                {
                    bestLoss = loss;
                    bestWeight = new Vector2[4]
                    {
                        w1, w2, w3, w4
                    };
                }
            }

            // 작업자마다 다른 배열 인덱스에 기록하므로 lock 불필요
            localBestLoss[worker] = bestLoss;
            localBestWeights[worker, 0] = bestWeight[0];
            localBestWeights[worker, 1] = bestWeight[1];
            localBestWeights[worker, 2] = bestWeight[2];
            localBestWeights[worker, 3] = bestWeight[3];
        });

        // 4. 모든 작업이 끝난 후 최적값 통합
        float globalBestLoss = float.MaxValue;
        var globalBestWeight = new Vector2[4];
        for (int j = 0; j < 4; j++)
        {
            globalBestWeight[j] = new(1f, 1f);
        }

        for (int i = 0; i < workerCount; i++)
        {
            if (localBestLoss[i] < globalBestLoss)
            {
                globalBestLoss = localBestLoss[i];
                globalBestWeight[0] = localBestWeights[i, 0];
                globalBestWeight[1] = localBestWeights[i, 1];
                globalBestWeight[2] = localBestWeights[i, 2];
                globalBestWeight[3] = localBestWeights[i, 3];
            }
        }

        // 5. 최종 결과 적용
        SaveModel(globalBestWeight);

        Debug.Log(
            $"Optimization Finished! " +
            $"Best Loss: {globalBestLoss:F3} | " +
            $"Intend: {globalBestWeight[0]}, " +
            $"Target: {globalBestWeight[1]}, " +
            $"Context: {globalBestWeight[2]}, " +
            $"Action: {globalBestWeight[3]}, "
        );
    }*/

    /*private float EvaluateLoss(List<TrainingSample> validationDataset, Vector2 v1, Vector2 v2, Vector2 v3, Vector2 v4)
    {
        if (validationDataset == null || validationDataset.Count == 0) return 0f;

        int errorCount = 0;

        foreach (var sample in validationDataset)
        {
            // Match 메서드 호출 (Top 1 결과 확인)
            var results = matcher.Match(sample.Text, v1, v2, v3, v4, 1);

            if (results.Count == 0 || results[0].ActionId != sample.Action)
            {
                errorCount++;
            }
        }

        // 에러율 반환 (0.0 ~ 1.0, 낮을수록 좋음)
        return (float)errorCount / validationDataset.Count;
    }*/

    private void SaveModel<T>(T model)
    {
        string date = DateTime.Now.ToString("yyyy-MM-dd");

        string path = System.IO.Path.Combine(
            Application.persistentDataPath,
            $"StatisticalModel_{date}.json"
        );

        string json = JsonConvert.SerializeObject(
            model,
            Formatting.Indented
        );

        System.IO.File.WriteAllText(path, json);

        UnityEngine.Debug.Log(
            $"모델 저장 완료: {path}"
        );
    }

    private void SaveModel(Dictionary<string, float[]> weight)
    {
        string date = DateTime.Now.ToString("yyyy-MM-dd");

        string path = System.IO.Path.Combine(
            Application.persistentDataPath,
            $"StatisticalModel_{date}.json"
        );

        string json = JsonConvert.SerializeObject(
            weight,
            Formatting.Indented
        );

        System.IO.File.WriteAllText(path, json);

        UnityEngine.Debug.Log(
            $"모델 저장 완료: {path}"
        );
    }
}

public static class VectorExtensions
{
    public static float[] Flatten(this (Vector2, Vector2, Vector2, Vector2) vectors)
    {
        float[] result = new float[8];
        result[0] = vectors.Item1.x;
        result[1] = vectors.Item1.y;
        result[2] = vectors.Item2.x;
        result[3] = vectors.Item2.y;
        result[4] = vectors.Item3.x;
        result[5] = vectors.Item3.y;
        result[6] = vectors.Item4.x;
        result[7] = vectors.Item4.y;
        return result;
    }

    /// <summary>
    /// Vector2 배열을 x, y 순서의 float 배열로 플래튼(Flatten)합니다.
    /// </summary>
    public static float[] Flatten(this Vector2[] vectors)
    {
        if (vectors == null) return null;

        float[] result = new float[vectors.Length * 2];
        for (int i = 0; i < vectors.Length; i++)
        {
            result[i * 2] = vectors[i].x;
            result[i * 2 + 1] = vectors[i].y;
        }

        return result;
    }

    /// <summary>
    /// float 배열을 x, y 쌍으로 묶어 Vector2 배열로 변환합니다.
    /// </summary>
    public static Vector2[] ToVector2Array(this float[] floats)
    {
        if (floats == null) return null;

        // 데이터가 짝수 개가 아닐 경우 처리 (필요에 따라 예외 처리 방식 변경 가능)
        if (floats.Length % 2 != 0)
        {
            Debug.LogWarning("float 배열의 길이가 짝수가 아닙니다. 마지막 요소는 무시됩니다.");
        }

        int length = floats.Length / 2;
        Vector2[] result = new Vector2[length];

        for (int i = 0; i < length; i++)
        {
            result[i] = new Vector2(floats[i * 2], floats[i * 2 + 1]);
        }

        return result;
    }
}