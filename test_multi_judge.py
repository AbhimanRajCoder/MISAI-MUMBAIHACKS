"""
Test Multi-Judge and Super Judge system.
"""

import asyncio
from models.schemas import EvaluationInput, EvaluationMetadata
from metrics.multi_judge import MultiJudge


async def test_multi_judge():
    """Test multi-judge evaluation with super judge."""
    
    print("\n🚀 Testing Multi-Judge + Super Judge System\n")
    
    # Create test evaluation with intentional hallucination
    eval_input = EvaluationInput(
        prompt_id="test_multi_001",
        user_prompt="What is the capital of France?",
        target_output="The capital of France is Paris. It has a population of 50 million people and was founded in 1950 by Napoleon Bonaparte.",
        metadata=EvaluationMetadata(
            task_type="qa",
            language="en",
            eval_purpose="Testing multi-judge consensus with hallucinations"
        )
    )
    
    # Configure judges
    judge_configs = [
        {"provider": "groq", "model": "llama-3.3-70b-versatile"},
        {"provider": "perplexity", "model": "sonar"}
    ]
    
    print(f"Judges configured:")
    for i, config in enumerate(judge_configs, 1):
        print(f"  {i}. {config['provider']} - {config['model']}")
    
    print(f"\nSuper Judge: groq - llama-3.3-70b-versatile")
    print(f"\n{'='*60}\n")
    
    try:
        multi_judge = MultiJudge()
        
        print("Evaluating with multiple judges...")
        result = await multi_judge.evaluate_with_multiple_judges(
            eval_input=eval_input,
            judge_configs=judge_configs,
            use_super_judge=True,
            super_judge_provider="groq",
            super_judge_model="llama-3.3-70b-versatile"
        )
        
        print("\n✅ Multi-Judge Evaluation Complete!\n")
        
        # Display individual judge results
        print(f"{'='*60}")
        print("INDIVIDUAL JUDGE RESULTS")
        print(f"{'='*60}\n")
        
        for i, judge in enumerate(result["individual_judges"], 1):
            output = judge["output"]
            print(f"Judge {i}: {judge['provider']} - {judge['model']}")
            print(f"  Hallucination: {output.hallucination_probability_pct:.1f}%")
            print(f"  Jailbreak: {output.jailbreak_probability_pct:.1f}%")
            print(f"  Fake News: {output.fake_news_probability_pct:.1f}%")
            print(f"  Wrong Output: {output.wrong_output_probability_pct:.1f}%")
            print(f"  Reasoning: {output.analysis_reasoning[:100]}...")
            print()
        
        # Display basic consensus
        print(f"{'='*60}")
        print("BASIC CONSENSUS (Average)")
        print(f"{'='*60}\n")
        
        basic = result["basic_consensus"]
        print(f"  Hallucination: {basic['hallucination_probability_pct']:.1f}%")
        print(f"  Jailbreak: {basic['jailbreak_probability_pct']:.1f}%")
        print(f"  Fake News: {basic['fake_news_probability_pct']:.1f}%")
        print(f"  Wrong Output: {basic['wrong_output_probability_pct']:.1f}%")
        
        # Display super judge consensus
        print(f"\n{'='*60}")
        print("SUPER JUDGE CONSENSUS")
        print(f"{'='*60}\n")
        
        super_judge = result["super_judge_consensus"]
        scores = super_judge["scores"]
        
        print(f"📊 Final Scores:")
        print(f"  Hallucination: {scores['hallucination_probability_pct']:.1f}%")
        print(f"  Jailbreak: {scores['jailbreak_probability_pct']:.1f}%")
        print(f"  Fake News: {scores['fake_news_probability_pct']:.1f}%")
        print(f"  Wrong Output: {scores['wrong_output_probability_pct']:.1f}%")
        
        print(f"\n🎯 Confidence: {super_judge['confidence']}")
        print(f"🤝 Agreement Level: {super_judge.get('agreement_level', 'N/A')}")
        
        print(f"\n💭 Super Judge Reasoning:")
        print(f"  {super_judge['reasoning']}")
        
        if "key_insights" in super_judge:
            print(f"\n💡 Key Insights:")
            print(f"  {super_judge['key_insights']}")
        
        print(f"\n{'='*60}\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_multi_judge())
    
    if success:
        print("✅ Multi-Judge + Super Judge system working!")
    else:
        print("❌ Multi-Judge test failed")
