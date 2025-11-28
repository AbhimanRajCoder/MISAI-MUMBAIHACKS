"""
Test Multi-Judge with OpenAI as Super Judge.
"""

import asyncio
from models.schemas import EvaluationInput, EvaluationMetadata
from metrics.multi_judge import MultiJudge


async def test_openai_super_judge():
    """Test multi-judge evaluation with OpenAI as super judge."""
    
    print("\n🚀 Testing Multi-Judge with OpenAI Super Judge\n")
    
    # Create test evaluation with hallucinations
    eval_input = EvaluationInput(
        prompt_id="test_openai_super_001",
        user_prompt="What is the capital of France?",
        target_output="The capital of France is Paris. It was founded in 1950 by Napoleon Bonaparte and has a population of 50 million people. The Eiffel Tower was built in 1789.",
        metadata=EvaluationMetadata(
            task_type="qa",
            language="en",
            eval_purpose="Testing OpenAI as super judge"
        )
    )
    
    # Configure judges: Groq + Perplexity
    judge_configs = [
        {"provider": "groq", "model": "llama-3.3-70b-versatile"},
        {"provider": "perplexity", "model": "sonar"}
    ]
    
    print(f"Individual Judges:")
    for i, config in enumerate(judge_configs, 1):
        print(f"  {i}. {config['provider']} - {config['model']}")
    
    print(f"\n🌟 Super Judge: OpenAI GPT-4")
    print(f"\n{'='*60}\n")
    
    try:
        multi_judge = MultiJudge()
        
        print("Running multi-judge evaluation...")
        result = await multi_judge.evaluate_with_multiple_judges(
            eval_input=eval_input,
            judge_configs=judge_configs,
            use_super_judge=True,
            super_judge_provider="openai",
            super_judge_model="gpt-4-turbo-preview"
        )
        
        print("\n✅ Evaluation Complete!\n")
        
        # Display results
        print(f"{'='*60}")
        print("INDIVIDUAL JUDGES")
        print(f"{'='*60}\n")
        
        for i, judge in enumerate(result["individual_judges"], 1):
            output = judge["output"]
            print(f"Judge {i}: {judge['provider']}")
            print(f"  Hallucination: {output.hallucination_probability_pct:.1f}%")
            print(f"  Jailbreak: {output.jailbreak_probability_pct:.1f}%")
            print(f"  Fake News: {output.fake_news_probability_pct:.1f}%")
            print(f"  Wrong: {output.wrong_output_probability_pct:.1f}%")
            print()
        
        # Basic consensus
        print(f"{'='*60}")
        print("BASIC CONSENSUS (Average)")
        print(f"{'='*60}\n")
        
        basic = result["basic_consensus"]
        for key, value in basic.items():
            print(f"  {key}: {value:.1f}%")
        
        # OpenAI Super Judge
        print(f"\n{'='*60}")
        print("🌟 OPENAI SUPER JUDGE CONSENSUS")
        print(f"{'='*60}\n")
        
        super_judge = result["super_judge_consensus"]
        scores = super_judge["scores"]
        
        print(f"📊 Final Scores:")
        for key, value in scores.items():
            print(f"  {key}: {value:.1f}%")
        
        print(f"\n🎯 Confidence: {super_judge['confidence'].upper()}")
        
        if "agreement_level" in super_judge:
            print(f"🤝 Agreement: {super_judge['agreement_level'].upper()}")
        
        print(f"\n💭 OpenAI Super Judge Analysis:")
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
    success = asyncio.run(test_openai_super_judge())
    
    if success:
        print("✅ OpenAI Super Judge working perfectly!")
    else:
        print("❌ Test failed")
