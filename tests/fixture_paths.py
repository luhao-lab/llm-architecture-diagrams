from llm_architecture_diagrams.paths import FIXTURES, architecture_path

def fixture_spec(name):
    if name == 'qwen3_8_max_source':
        return architecture_path('qwen3_8_max')
    legacy = FIXTURES/'specs'/f'{name}.json'
    return legacy if legacy.is_file() else architecture_path(name)
