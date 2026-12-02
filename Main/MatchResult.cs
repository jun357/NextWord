using System.Collections.Generic;
using System.Text;

public class MatchResult
{
    public string ActionId;
    public Dictionary<SlotFeature, string> Feature;
    public Dictionary<SlotFeature, float> FeatureScore;
    //public float ActionScore;
    public float FinalScore;

    public MatchResult(
        string actionId,
        Dictionary<SlotFeature, string> feature,
        Dictionary<SlotFeature, float> FeatureScore,
        //float actionScore,
        float finalScore
    )
    {
        ActionId = actionId;
        Feature = feature;
        this.FeatureScore = FeatureScore;
        //ActionScore = actionScore;
        FinalScore = finalScore;
    }

    public override string ToString()
    {
        StringBuilder sb = new();
        //sb.Append($"ACTION={ActionId}({ActionScore:F3}) / ");
        foreach ((SlotFeature key, string value) in Feature)
            sb.Append($"{key}={value}({FeatureScore[key]:F3}) / ");
        sb.Append($"Final={FinalScore:F3} / ");
        return sb.ToString();
    }
}