using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

public class IsolatedSample
{
    public SlotFeature slotFeature;
    public string label = SlotMatcher.NULL_LABEL;
    public Dictionary<string, float> charFRQ;
    public Dictionary<string, float> wordFRQ;
    public int count;
}

public class SlotMatcher
{
    public const string NULL_LABEL = "NULL";

    public class SlotResult
    {
        public string BestLabel;

        public float BestScore;

        public float SecondScore;

        public float RelativeGap;

        public bool Explicit;

        public Dictionary<string, (float, int)> Scores = new();

        public SlotResult()
        {
        }
    }

    public float CharacterWeight { get; set; } = 1f;
    public float WordWeight { get; set; } = 1f;

    // 실제 evidence 기준
    public float ExplicitThreshold { get; set; } = 0.20f;

    // 1등이 2등보다 얼마나 우세해야 하는가
    public float ExplicitGap { get; set; } = 0.10f;

    private readonly FeatureScorer scorer;

    public SlotMatcher(
        FeatureScorer scorer)
    {
        this.scorer = scorer;
    }

    /*
    // =========================================================
    // INTENT
    // =========================================================

    public SlotResult MatchIntent(
        IList<ActionTrainingSample> samples,
        string input)
    {
        return Match(samples, input, x => x.Feature.Intend);
    }

    // =========================================================
    // TARGET
    // =========================================================

    public SlotResult MatchTarget(
        IList<ActionTrainingSample> samples,
        string input)
    {
        return Match(samples, input, x => x.Feature.Target);
    }

    // =========================================================
    // CONTEXT
    // =========================================================

    public SlotResult MatchContext(
        IList<ActionTrainingSample> samples,
        string input)
    {
        return Match(samples, input, x => x.Feature.Context);
    }*/

    // =========================================================
    // Generic slot matching
    // =========================================================

    /*public (Vector2[], Dictionary<(SlotFeature, string), Vector2>) Match(
        IReadOnlyDictionary<string, int> charTf,
        IReadOnlyDictionary<string, int> wordTf,
        IList<ActionTrainingSample> samples
    )
    {
        var Scores = new Vector2[samples.Count];
        Dictionary<(SlotFeature, string), Vector2> featureScore = new();

        int idx = 0;
        foreach (ActionTrainingSample sample in samples)
        {
            string intend = sample.Feature.Intend;
            //Index.AddIntoCollection((SlotFeature.Intend, intend), idx);

            string target = sample.Feature.Target;
            //Index.AddIntoCollection((SlotFeature.Target, target), idx);

            string context = sample.Feature.Context;
            //Index.AddIntoCollection((SlotFeature.Context, context), idx);

            Vector2 rawScore = scorer.ExtractScore(charTf, wordTf, sample.charFRQ, sample.wordFRQ);
            Scores[idx] = rawScore;
            featureScore.AddInto((SlotFeature.Intend, intend), rawScore);
            featureScore.AddInto((SlotFeature.Target, target), rawScore);
            featureScore.AddInto((SlotFeature.Context, context), rawScore);

            idx++;
        }

        return (Scores, featureScore);
    }
    
    public Dictionary<(SlotFeature, string), Vector2> Match3(
        IReadOnlyDictionary<string, int> charTf,
        IReadOnlyDictionary<string, int> wordTf,
        IList<ActionTrainingSample> samples,
        Dictionary<(SlotFeature,string),IsolatedSample> isolatedSamples
    )
    {
        Dictionary<(SlotFeature, string), Vector2> featureScore = new();

        foreach (ActionTrainingSample sample in samples)
        {
            string intend = sample.Feature.Intend;
            string target = sample.Feature.Target;
            string context = sample.Feature.Context;

            Vector2 rawScore = scorer.ExtractScore(charTf, wordTf, sample.charFRQ, sample.wordFRQ);

            Vector2 intendScore;
            if (isolatedSamples.TryGetValue((SlotFeature.Intend, intend), out IsolatedSample intendSample))
                intendScore = scorer.ExtractScore(charTf, wordTf, intendSample.charFRQ, intendSample.wordFRQ);
            else
            {
                if (intend != NULL_LABEL)
                    Debug.LogError((SlotFeature.Intend, intend));
                intendScore = Vector2.zero;
            }

            Vector2 targetScore;
            if (isolatedSamples.TryGetValue((SlotFeature.Target, target), out IsolatedSample targetSample))
                targetScore = scorer.ExtractScore(charTf, wordTf, targetSample.charFRQ, targetSample.wordFRQ);
            else
            {
                if (target != NULL_LABEL)
                    Debug.LogError((SlotFeature.Target, target));
                targetScore = Vector2.zero;
            }

            Vector2 contextScore;
            if (isolatedSamples.TryGetValue((SlotFeature.Context, context), out IsolatedSample contextSample))
                contextScore = scorer.ExtractScore(charTf, wordTf, contextSample.charFRQ, contextSample.wordFRQ);
            else
            {
                if (context != NULL_LABEL)
                    Debug.LogError((SlotFeature.Context, context));
                contextScore = Vector2.zero;
            }
            
            featureScore.AddInto((SlotFeature.Intend, intend), rawScore + intendScore);
            featureScore.AddInto((SlotFeature.Target, target), rawScore + targetScore);
            featureScore.AddInto((SlotFeature.Context, context), rawScore + contextScore);
            featureScore.AddInto((SlotFeature.Action, sample.ActionId), rawScore);
        }

        return featureScore;
    }

    public Dictionary<(SlotFeature, string), Vector2> Match4(
    IReadOnlyDictionary<string, int> charTf,
    IReadOnlyDictionary<string, int> wordTf,
    IList<ActionTrainingSample> samples
)
    {
        Dictionary<(SlotFeature, string), Vector2> featureScore = new();
        Dictionary<(SlotFeature, string), int> featureCount = new();

        foreach (ActionTrainingSample sample in samples)
        {
            string intend = sample.Feature.Intend;
            string target = sample.Feature.Target;
            string context = sample.Feature.Context;

            Vector2 rawScore = scorer.ExtractScore(
                charTf, wordTf, sample.charFRQ, sample.wordFRQ
            );

            AddScore((SlotFeature.Intend, intend), rawScore);
            AddScore((SlotFeature.Target, target), rawScore);
            AddScore((SlotFeature.Context, context), rawScore);
            AddScore((SlotFeature.Action, sample.ActionId), rawScore);
        }

        // 1. 등장 횟수로 평균 계산
        foreach (var key in featureScore.Keys.ToArray())
        {
            featureScore[key] /= featureCount[key];
        }

        // 2. Feature별 Softmax
        foreach (SlotFeature feature in Enum.GetValues(typeof(SlotFeature)))
        {
            var logits = featureScore
                .Where(x => x.Key.Item1 == feature)
                .ToDictionary(x => x.Key.Item2, x => x.Value);

            var probabilities = StatisticalMatcher.Softmax(logits);

            foreach (var (key, probability) in probabilities)
                featureScore[(feature, key)] = probability;
        }

        return featureScore;

        // 점수 및 등장 횟수 누적
        void AddScore((SlotFeature, string) key, Vector2 score)
        {
            featureScore.AddInto(key, score);
            featureCount.AddInto(key, 1);
        }
    }

    public Dictionary<(SlotFeature, string), Vector2> Match2(
    IReadOnlyDictionary<string, int> charTf,
    IReadOnlyDictionary<string, int> wordTf,
    IList<ActionTrainingSample> samples
)
    {
        Dictionary<(SlotFeature, string), Vector2> featureScore = new();
        Dictionary<(SlotFeature, string), int> featureCount = new();

        foreach (ActionTrainingSample sample in samples)
        {
            string intend = sample.Feature.Intend;
            string target = sample.Feature.Target;
            string context = sample.Feature.Context;

            Vector2 rawScore = scorer.ExtractScore(
                charTf, wordTf, sample.charFRQ, sample.wordFRQ
            );

            AddScore((SlotFeature.Intend, intend), rawScore);
            AddScore((SlotFeature.Target, target), rawScore);
            AddScore((SlotFeature.Context, context), rawScore);
            AddScore((SlotFeature.Action, sample.ActionId), rawScore);
        }

        // 1. 등장 횟수로 평균 계산
        foreach (var key in featureScore.Keys.ToArray())
        {
            featureScore[key] /= featureCount[key];
        }

        return featureScore;

        // 점수 및 등장 횟수 누적
        void AddScore((SlotFeature, string) key, Vector2 score)
        {
            featureScore.AddInto(key, score);
            featureCount.AddInto(key, 1);
        }
    }*/

    public Dictionary<(SlotFeature, string), Vector2> Match5(
        IReadOnlyDictionary<string, int> charTf,
        IReadOnlyDictionary<string, int> wordTf,
        IList<ActionTrainingSample> samples
    )
    {
        Dictionary<(SlotFeature Feature, string Value), Vector2> featureScore = new();
        //Dictionary<(SlotFeature, string), int> featureCount = new();

        foreach (ActionTrainingSample sample in samples)
        {
            //string intend = sample.Feature.Intend;
            //string target = sample.Feature.Target;
            //string context = sample.Feature.Context;

            Vector2 rawScore = scorer.ExtractScore(
                charTf, wordTf, sample.charFRQ, sample.wordFRQ
            );

            foreach ((var key, string value) in sample.Feature)
                AddScore((key, value), rawScore);
            //AddScore((SlotFeature.Target, target), rawScore);
            //AddScore((SlotFeature.Context, context), rawScore);
            //AddScore((SlotFeature.Action, sample.ActionId), rawScore);
        }

        // 1. 등장 횟수로 평균 계산
        foreach (var key in featureScore.Keys.ToArray())
        {
            //featureScore[key] /= featureCount[key];
            featureScore[key] /= StatisticalMatcher.keyset[key];
        }

        // Feature별 Softmax
        foreach (SlotFeature feature in Enum.GetValues(typeof(SlotFeature)))
        {
            var logits = featureScore
                .Where(x => x.Key.Feature == feature)
                .ToDictionary(x => x.Key.Value, x => x.Value);

            // Vector2 로짓 평균 계산
            Vector2 mean = Vector2.zero;

            foreach (var value in logits.Values)
                mean += value;

            if (logits.Count > 0)
                mean /= logits.Count;

            // 평균을 빼서 중심화
            var centeredLogits = logits.ToDictionary(
                x => x.Key,
                x => x.Value - mean
            );

            var probabilities = StatisticalMatcher.SoftmaxSum(centeredLogits);

            foreach (var (key, probability) in probabilities)
            {
                Vector2 logit = centeredLogits[key];
                var p = probability;
                // 최종 스코어
                featureScore[(feature, key)] = logit + mean;
            }
        }

        return featureScore;

        // 점수 및 등장 횟수 누적
        void AddScore((SlotFeature, string) key, Vector2 score)
        {
            featureScore.AddInto(key, score);
            //featureCount.AddInto(key, 1);
        }

        /*void AddScore((SlotFeature, string) key, Vector2 score)
        {
            if (!featureScore.TryGetValue(key, out var best))
            {
                featureScore[key] = score;
                return;
            }
            float bestX = Mathf.Max(best.x, score.x);
            float bestY = Mathf.Max(best.y, score.y);
            featureScore[key] = new(bestX, bestY);
        }*/
    }

    public Dictionary<SlotFeature, (string, Vector2)> GetBestMatch(Dictionary<(SlotFeature, string), Vector2> featureScore)
    {
        // SlotFeature별 최고점 라벨
        Dictionary<SlotFeature, (string, Vector2)> bestFeatures = new();
        foreach (KeyValuePair<(SlotFeature, string), Vector2> pair in featureScore)
        {
            var (feature, label) = pair.Key;
            Vector2 score = pair.Value;

            if (!bestFeatures.TryGetValue(feature, out var current) ||
                score.x + score.y > current.Item2.x + current.Item2.y)
            {
                bestFeatures[feature] = (label, score);
            }
        }

        return bestFeatures;
    }

    /*private SlotResult Match(
        IList<ActionTrainingSample> samples,
        string input,
        Func<ActionTrainingSample, string> labelSelector)
    {
        Dictionary<string, (float, int)> labelScores =
            new Dictionary<string, (float, int)>(
                StringComparer.OrdinalIgnoreCase);

        foreach (ActionTrainingSample sample in samples)
        {
            string label = labelSelector(sample) ?? Normalizer.NULL_LABEL;

            float score =
                scorer.Score(
                    sample,
                    input,
                    CharacterWeight,
                    WordWeight);

            if (!labelScores.ContainsKey(label))
                labelScores[label] = (0f, 0);

            // label을 대표하는 최고 evidence
            //if (score > labelScores[label])
            labelScores[label] = (labelScores[label].Item1 + score, labelScores[label].Item2 + 1)
            // samples.Count
            ;
        }

        return BuildResult(labelScores);
    }*/

    // =========================================================
    // Result
    // =========================================================

    public static float ToScore((float, int) entry)
    {
        return entry.Item2 == 0 ? 0 : entry.Item1 / entry.Item2;
    }

    private SlotResult BuildResult(
        Dictionary<string, (float, int)> scores)
    {
        SlotResult result = new();

        result.Scores = scores;

        if (scores.Count == 0)
        {
            result.BestLabel = NULL_LABEL;

            return result;
        }

        List<KeyValuePair<string, (float, int)>> ordered = scores.OrderByDescending(x => ToScore(x.Value)).ToList();

        result.BestLabel = ordered[0].Key;

        result.BestScore = ToScore(ordered[0].Value);

        result.SecondScore = ordered.Count >= 2 ? ToScore(ordered[1].Value) : 0f;

        if (result.BestScore > 0f)
        {
            result.RelativeGap =
                (result.BestScore -
                 result.SecondScore)
                /
                result.BestScore;
        }

        bool notNull =
            result.BestLabel != NULL_LABEL;

        bool enoughEvidence =
            result.BestScore >=
            ExplicitThreshold;

        bool enoughSeparation =
            result.RelativeGap >=
            ExplicitGap;

        result.Explicit =
            notNull &&
            enoughEvidence &&
            enoughSeparation;

        return result;
    }
}

public static class Vector2Extensions
{
    public static void Deconstruct(
        this Vector2 vector,
        out float x,
        out float y)
    {
        x = vector.x;
        y = vector.y;
    }
}