import warnings


def gsm8kfilter(document, record):
    '''
    gsm8k fields: ['messages']
    {'messages': 
        [{'role': 'user', 'content': 'Mimi picked up 2 dozen seashells on the beach.  Kyle found twice as many shells as Mimi and put them in his pocket. Leigh grabbed one-third of the shells that Kyle found.  How many seashells did Leigh have?'},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Mimi has 2 x 12 = '},
        {'type': 'python', 'text': '2*12'},
        {'type': 'python_output', 'text': '24'},
        {'type': 'text', 'text': '24 sea shells.\nKyle has 24 x 2 = '},
        {'type': 'python', 'text': '24*2'},
        {'type': 'python_output', 'text': '48'},
        {'type': 'text', 'text': '48 sea shells.\nLeigh has 48 / 3 = '},
        {'type': 'python', 'text': '48/3'},
        {'type': 'python_output', 'text': '16'},
        {'type': 'text', 'text': '16 sea shells.\n#### 16'}]}]}
    '''
    
    #Remove examples with computation size exceeding the threshold
    max_computation_steps = 3
    if (len(record['messages']) > 2 + 3 * max_computation_steps):
        return 0
    
    #Remove questions with extensively long prompts:
    max_prompt_length = 150
    if (len(record['messages'][0]['content']) > max_prompt_length):
        return 0
    return 1

def mbppfilter(document, record):
    '''
    mbpp fields: ['messages']
    {'messages':
        [{'role': 'user', 'content': 'Write a function to find the longest chain which can be formed from the given set of pairs.\nYour code should pass this test:\nassert max_chain_length([Pair(5, 24), Pair(15, 25),Pair(27, 40), Pair(50, 60)], 4) == 3'},
        {'role': 'assistant', 'content': '```python\nclass Pair(object): \n\tdef __init__(self, a, b): \n\t\tself.a = a \n\t\tself.b = b \ndef max_chain_length(arr, n): \n\tmax = 0\n\tmcl = [1 for i in range(n)] \n\tfor i in range(1, n): \n\t\tfor j in range(0, i): \n\t\t\tif (arr[i].a > arr[j].b and\n\t\t\t\tmcl[i] < mcl[j] + 1): \n\t\t\t\tmcl[i] = mcl[j] + 1\n\tfor i in range(n): \n\t\tif (max < mcl[i]): \n\t\t\tmax = mcl[i] \n\treturn max\n```'}]}
    '''
    #Remove examples with more than 4 lines of code
    max_loc = 4
    if ((record['messages'][1]['content']).count('\n') > 4 + max_loc):
        return 0

    #Remove examples with more than 80 characters of question
    max_prompt_length = 80
    if (len(record['messages'][0]['content'].split('\n')[0]) > max_prompt_length):
        return 0
    return 1

def tinygsmfilter(document, record):
    '''
    tinygsm fields: ['messages']
    {'messages': 
        [{'role': 'user', 'content': 'Write a Python function `solution()` that computes and returns the numerical answer to this problem.\nMark has 10 crayons. He gives 2 crayons to his younger sister and loses another 4 while he was playing. How many crayons does Mark have left?'},
        {'role': 'assistant', 'content': '```python\ndef solution() -> int:\n    """\n    Mark has 10 crayons.\n    He gives 2 crayons to his younger sister and loses another 4 while he was playing.\n    How many crayons does Mark have left?\n    """\n    crayonsTotal = 10\n    crayonsGiven = 2\n    crayonsLost = 4\n    crayonsLeft = crayonsTotal - crayonsGiven - crayonsLost\n    result = crayonsLeft\n\n    return result\n```'}]}
    '''
    #Remove examples with more than 400 characters of prompt
    max_prompt_length = 400
    if (len(record['messages'][0]['content']) > max_prompt_length):
        return 0
    
    #Remove examples with more than 5 lines of code, excluding comments
    max_loc = 5
    substring_a = (record['messages'][1]['content']).split("\"\"\"")
    substring_b = (record['messages'][1]['content']).split("\'\'\'")
    if len(substring_a) > len(substring_b):
        substring = substring_a
    else:
        substring = substring_b
    assert(len(substring) % 2 == 1)
    prompt = ""
    for i, v in enumerate(substring):
        if i % 2 == 0:
            prompt += v
    
    if prompt.count('\n') > 3 + max_loc:
        return 0
    return 1

def web_propre(document, record):
    """Keeps FineWeb pages that are confidently English and not too short (see analysis/explore_fineweb.py)."""
    return record["language_score"] >= 0.9 and record["token_count"] >= 200


# SFT filters for MetaMathQA, SmolTalk and Magicoder
# For SFT data, `record` is only the conversation {"messages": [...]}, so the rules look at the text

def metamath_plain(document, record):
    #Drop the SV and FOBAR problems, which ask for an "unknown variable"

    question = record["messages"][0]["content"]
    return "unknown variable" not in question.lower()


seen_metamath_problems = set()


def numbers_in(text):
    # "5 bars at $12 each" -> ["12", "5"]
    found, current = [], ""
    for character in text + " ":
        if character.isdigit():
            current += character
        elif current:
            found.append(current)
            current = ""
    return sorted(found)


def metamath_dedup(document, record):
    # MetaMath repeats each GSM8K train problem ~22 times (same question with a new answer, or reworded).
    # Keep one copy per problem: copies have the same numbers in the question and the same final answer.

    if not metamath_plain(document, record):
        return False
    question = record["messages"][0]["content"]
    answer = record["messages"][1]["content"]
    if "<<" in answer:  # GSM8K calculator marks left as plain text, the model would copy them without calling the tool
        return False

    final_answer = answer.split("The answer is:")[-1].strip()
    problem = (tuple(numbers_in(question)), final_answer)
    if problem in seen_metamath_problems:
        return False
    seen_metamath_problems.add(problem)
    return True


def smoltalk_code(document, record):
    # Keep single questions that ask for a Python function and get Python code back
    
    questions = [m["content"] for m in record["messages"] if m["role"] == "user"]
    answers = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
    if len(questions) != 1:
        return False
    asks_for_python_function = "python function" in questions[0].lower()
    return asks_for_python_function and "```python" in answers[0]


ALLOWED_IMPORTS = ["typing", "math", "re", "collections", "itertools", "functools", "heapq", "bisect", "string"]


def magicoder_short(document, record):
    # Keep short answers with one or two functions, no classes and only simple imports

    answer = record["messages"][1]["content"]
    parts = answer.split("```")
    if len(parts) < 3:
        return False
    code_block = parts[1]
    code = code_block.split("\n", 1)[-1]  # drop the first line of the block, e.g. "python"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(code, "magicoder", "exec")
    except SyntaxError:
        return False

    lines = [line.strip() for line in code.split("\n")]
    code_lines = [line for line in lines if line != "" and not line.startswith("#")]

    number_of_functions = sum(line.startswith("def ") for line in code_lines)
    has_class = any(line.startswith("class ") for line in code_lines)

    imported_modules = []
    for line in code_lines:
        if line.startswith("import ") or line.startswith("from "):
            module = line.split()[1]  # "import numpy as np" -> "numpy"
            imported_modules.append(module.split(".")[0])  # "os.path" -> "os"
    only_allowed_imports = all(module in ALLOWED_IMPORTS for module in imported_modules)

    return (1 <= number_of_functions <= 2
            and not has_class
            and only_allowed_imports
            and len(code_lines) <= 15)
