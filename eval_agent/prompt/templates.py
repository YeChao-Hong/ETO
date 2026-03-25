# import os
# import json



# PROMPT_WITH_ICL_TEMPLATE = """{instruction}
# {icl_prompt}

# {examples}

# Now, it's your turn and here is the task.
# {task}"""



# def prompt_with_icl(instruction, raw_icl, cur_task, icl_num=2, memory_block=None):
#     examples = ""
#     messages = [{
#         "role": "user",
#         "content": instruction
#     }]
#     for i in range(min(icl_num, len(raw_icl))):
#         for j in range(len(raw_icl[i])):
#             cur_content = raw_icl[i][j]['content']
#             if i == 0 and j == 0:
#                 messages.append({
#                     "role": "assistant",
#                     "content": "OK"
#                 })
#                 messages.append({
#                     "role": "user",
#                     "content": cur_content
#                 })
#                 if icl_num > 1:
#                     examples += f"Example task {i + 1}:\n"
#                 examples += cur_content + '\n'
#                 continue
#             elif i != 0 and j == 0:
#                 if icl_num > 1:
#                     examples += f"\nExample task {i + 1}:\n"
#                     examples += cur_content + '\n'
#                 else:
#                     examples += '\n' + cur_content + '\n'
#                 messages.append({
#                     "role": "user",
#                     "content": cur_content
#                 })
#                 continue
#             # user
#             if j % 2 == 0:
#                 examples += cur_content + '\n\n'
#                 messages.append({
#                     "role": "user",
#                     "content": cur_content
#                 })
#             # assistant
#             else:
#                 examples += cur_content + '\n'
#                 messages.append({
#                     "role": "assistant",
#                     "content": cur_content
#                 })
#     icl_prompt = f"Here are {icl_num} examples." if icl_num > 1 else f"Here is an example."
#     # place memory block after the examples and before the task
#     memory_block = memory_block or ""
#     # construct a template that inserts memory_block between examples and the final task prompt
#     PROMPT_WITH_MEMORY = """{instruction}
# ---
# {icl_prompt}

# {examples}
# ---

# {memory_block}
# Now, it's your turn and here is the task.
# {task}"""
#     prompt = PROMPT_WITH_MEMORY.format(instruction=instruction, icl_prompt=icl_prompt, examples=examples, memory_block=memory_block, task=cur_task)
#     messages.append({
#         "role": "user",
#         "content": cur_task
#     })
#     # if a memory block is provided, also append it as a user message for 'conversation' icl_format
#     if memory_block:
#         messages.insert(-1, {"role": "user", "content": memory_block})

#     return prompt, messages

import os
import json



PROMPT_WITH_ICL_TEMPLATE = """{instruction}
{icl_prompt}

{examples}

Now, it's your turn and here is the task.
{task}"""



def prompt_with_icl(instruction, raw_icl, cur_task, icl_num=2, memory_block=None):
    examples = ""
    messages = [{
        "role": "user",
        "content": instruction
    }]
    for i in range(min(icl_num, len(raw_icl))):
        for j in range(len(raw_icl[i])):
            cur_content = raw_icl[i][j]['content']
            if i == 0 and j == 0:
                messages.append({
                    "role": "assistant",
                    "content": "OK"
                })
                messages.append({
                    "role": "user",
                    "content": cur_content
                })
                if icl_num > 1:
                    examples += f"Example task {i + 1}:\n"
                examples += cur_content + '\n'
                continue
            elif i != 0 and j == 0:
                if icl_num > 1:
                    examples += f"\nExample task {i + 1}:\n"
                    examples += cur_content + '\n'
                else:
                    examples += '\n' + cur_content + '\n'
                messages.append({
                    "role": "user",
                    "content": cur_content
                })
                continue
            # user
            if j % 2 == 0:
                examples += cur_content + '\n\n'
                messages.append({
                    "role": "user",
                    "content": cur_content
                })
            # assistant
            else:
                examples += cur_content + '\n'
                messages.append({
                    "role": "assistant",
                    "content": cur_content
                })
    icl_prompt = f"Here are {icl_num} examples." if icl_num > 1 else f"Here is an example."
    # place memory block after the examples and before the task
    memory_block = memory_block or ""
    # construct a template that inserts memory_block between examples and the final task prompt
#     PROMPT_WITH_MEMORY = """{instruction}
# ---
# {icl_prompt}

# {examples}
# ---

# {memory_block}
# Now, it's your turn and here is the task.
# {task}"""
#     prompt = PROMPT_WITH_MEMORY.format(instruction=instruction, icl_prompt=icl_prompt, examples=examples, memory_block=memory_block, task=cur_task)
#     messages.append({
#         "role": "user",
#         "content": cur_task
#     })
#     # if a memory block is provided, also append it as a user message for 'conversation' icl_format
#     if memory_block:
#         messages.insert(-1, {"role": "user", "content": memory_block})

#     return prompt, messages


    PROMPT_WITH_MEMORY = """{instruction}
    
{memory_block}
---
{icl_prompt}

{examples}
---

Now, it's your turn and here is the task.
{task}"""
    prompt = PROMPT_WITH_MEMORY.format(instruction=instruction, icl_prompt=icl_prompt, examples=examples, memory_block=memory_block, task=cur_task)
    messages.append({
        "role": "user",
        "content": cur_task
    })
    # if a memory block is provided, also append it as a user message for 'conversation' icl_format
    if memory_block:
        messages.insert(-1, {"role": "user", "content": memory_block})

    return prompt, messages

#     PROMPT_WITH_MEMORY = """{instruction}

# {memory_block}
# Now, it's your turn and here is the task.
# {task}"""
#     prompt = PROMPT_WITH_MEMORY.format(instruction=instruction,  memory_block=memory_block, task=cur_task)
#     messages.append({
#         "role": "user",
#         "content": cur_task
#     })
#     # if a memory block is provided, also append it as a user message for 'conversation' icl_format
#     if memory_block:
#         messages.insert(-1, {"role": "user", "content": memory_block})

#     return prompt, messages