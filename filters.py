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
    """Garde les pages FineWeb sûres d'être en anglais et pas trop courtes (voir analysis/explore_fineweb.py)."""
    return record["language_score"] >= 0.9 and record["token_count"] >= 200
