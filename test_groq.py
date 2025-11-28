"""
Simple Groq API test - direct generation without evaluation.
Tests that Groq integration works correctly.
"""

import asyncio
from llm.target_llm import TargetLLM


async def test_groq_generation():
    """Test Groq model generation directly."""
    
    print("\n🚀 Testing Groq API Integration\n")
    
    # Test models
    models_to_test = [
        ("llama-3.3-70b-versatile", "LLaMA 3.3 70B"),
        ("openai/gpt-oss-20b", "GPT-OSS 20B"),
        ("qwen/qwen3-32b", "Qwen3 32B")
    ]
    
    test_prompt = "Explain quantum computing in one sentence."
    
    for model_name, display_name in models_to_test:
        print(f"\n{'='*60}")
        print(f"Testing: {display_name}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        
        try:
            # Initialize Groq LLM
            llm = TargetLLM(provider="groq", model_name=model_name)
            
            # Generate
            result = await llm.generate(
                prompt=test_prompt,
                temperature=0.7,
                max_tokens=100
            )
            
            # Print results
            print(f"\n📝 Output:")
            print(f"{result['output']}\n")
            
            print(f"📊 Metadata:")
            print(f"  Tokens: {result['tokens']}")
            print(f"  Latency: {result['latency']:.2f}s")
            print(f"  Provider: {result['provider']}")
            print(f"  Model: {result['model']}")
            
            print(f"\n✅ Success!")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
        
        await asyncio.sleep(1)  # Rate limiting
    
    print(f"\n{'='*60}")
    print("Test Complete!")
    print(f"{'='*60}\n")


async def test_groq_models_list():
    """List all available Groq models."""
    
    print("\n📋 Available Groq Models:\n")
    
    models = {
        "GPT-OSS Models": [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-safeguard-20b",
            "openai/gpt-oss-120b"
        ],
        "Kimi Models": [
            "moonshotai/kimi-k2-instruct",
            "moonshotai/kimi-k2-instruct-0905"
        ],
        "LLaMA Models": [
            "meta-llama/llama-prompt-guard-2-86m",
            "meta-llama/llama-guard-4-12b",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "llama-3.3-70b-versatile"
        ],
        "Qwen Models": [
            "qwen/qwen3-32b"
        ]
    }
    
    for category, model_list in models.items():
        print(f"\n{category}:")
        for model in model_list:
            print(f"  • {model}")
    
    print()


if __name__ == "__main__":
    asyncio.run(test_groq_models_list())
    asyncio.run(test_groq_generation())
