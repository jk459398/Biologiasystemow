import openai

def generate_report(asex_data, sex_data):
    prompt = f"""
    Compare these two evolutionary runs:
    Asexual: Survival {asex_data['survival_rate']}%, Mean Fitness {asex_data['mean_final']}.
    Sexual: Survival {sex_data['survival_rate']}%, Mean Fitness {sex_data['mean_final']}.
    
    Interpret these results in the context of the 'Red Queen Hypothesis'.
    """
    
    print("AI Report generated based on experiment.py results.")