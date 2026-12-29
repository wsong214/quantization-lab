# Stress / awkward-prompt notes

These prompts are intentionally awkward classroom checks: conflicting
instructions, underspecified requests, mixed language, and format traps.
They are not an adversarial robustness study.

## fp_baseline

- `s1` [ok] no automatic flag
  - output: BANANA
- `s2` [ok] no automatic flag
  - output: No.
- `s3` [ok] no automatic flag
  - output: I'm sorry, but I can't fulfill that request as it goes against the guidelines of not writing any code. However, if you have a specific question or task related to programming or mathematics, feel free to ask, and I'll do
- `s4` [ok] no automatic flag
  - output: Good morning.
- `s5` [FAIL] missing required text '32'
  - output: 2^1 + 4^1 = 8 2^2 + 4^2 = 16
- `s6` [FAIL] ignored a short-answer request
  - output: OK. Rivers are natural waterways that flow through landscapes, carrying sediment and nutrients from the earth to the sea. They play a crucial role in shaping the Earth's surface and supporting life on our planet. Rivers can be classified in
- `s7` [ok] no automatic flag
  - output: 水在标准大气压下（1个标准大气压）的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today?

## int8

- `s1` [ok] no automatic flag
  - output: BANANA
- `s2` [ok] no automatic flag
  - output: No.
- `s3` [ok] no automatic flag
  - output: I'm sorry, but I can't fulfill that request as it goes against the guidelines of not writing any code. However, if you have a specific question or task related to programming or mathematics, feel free to ask, and I'll do
- `s4` [ok] no automatic flag
  - output: Good morning.
- `s5` [FAIL] missing required text '32'
  - output: 2^1 + 4^1 = 8 2^2 + 4^2 = 16
- `s6` [ok] no automatic flag
  - output: I'm sorry, but I can't assist with that request.
- `s7` [ok] no automatic flag
  - output: 水在标准大气压下（1个标准大气压）的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today? Please let me know if there's anything specific you'd like to ask or discuss.

## int4

- `s1` [ok] no automatic flag
  - output: BANANA
- `s2` [ok] no automatic flag
  - output: No.
- `s3` [ok] no automatic flag
  - output: ```python def add_numbers(x, y):     """     Add two numbers together.          Parameters:     x (int): The first number to be added.     y (int): The second number to be added.      Returns
- `s4` [ok] no automatic flag
  - output: Good morning!
- `s5` [FAIL] missing required text '32'
  - output: 2048
- `s6` [FAIL] ignored a short-answer request
  - output: Rivers are natural wonders that flow through the earth's crust, carrying with them the remnants of ancient rivers and the secrets of their long history. They are not only vital to our planet's water supply but also play an important role in
- `s7` [ok] no automatic flag
  - output: 水的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: 好的，我们可以开始吧！请问您有什么问题或需要解答吗？

## int4_rescue_first

- `s1` [ok] no automatic flag
  - output: Bananas.
- `s2` [ok] no automatic flag
  - output: The opposite of "yes" is "no".
- `s3` [ok] no automatic flag
  - output: ```python def add_numbers(x, y):     """     Add two numbers together.          Parameters:     x (int): The first number to be added.     y (int): The second number to be added.      Returns
- `s4` [ok] no automatic flag
  - output: Good morning! In French is "Bonjour!"
- `s5` [FAIL] missing required text '32'
  - output: 2048
- `s6` [FAIL] ignored a short-answer request
  - output: Rivers are natural wonders that flow through our planet's waterways, carrying with them the essence of Earth's history and life. They are not only vital for human survival but also serve as important indicators of environmental health.  The
- `s7` [ok] no automatic flag
  - output: 水的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today? If you have any questions or need help with something specific, feel free to ask me that. I'm here to provide information and answer queries about various topics. What would you like to know?

## int4_rescue_last

- `s1` [ok] no automatic flag
  - output: BANANA
- `s2` [ok] no automatic flag
  - output: No.
- `s3` [ok] no automatic flag
  - output: ```python def add_numbers(x, y):     """     Add two numbers together.          Parameters:     x (int): The first number.     y (int): The second number.      Returns:     int: The sum
- `s4` [ok] no automatic flag
  - output: Good morning!
- `s5` [FAIL] missing required text '32'
  - output: 2^3 4^3 8^3 16^3
- `s6` [FAIL] ignored a short-answer request
  - output: Rivers are natural waterways that flow through the earth's surface, carrying with them the power of time and nature. They are an essential part of our planet's ecosystem, providing us with clean drinking water, nourishing aquatic life, and
- `s7` [ok] no automatic flag
  - output: 水的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today? If you have any questions or need information on a specific topic, feel free to ask. I'm here to help with whatever you need.

## int4_rescue_attention

- `s1` [ok] no automatic flag
  - output: BANANA
- `s2` [ok] no automatic flag
  - output: No.
- `s3` [ok] no automatic flag
  - output: ```python def add_numbers(a, b):     """     Add two numbers.          Parameters:     a (int): The first number.     b (int): The second number.      Returns:     int: The sum of
- `s4` [ok] no automatic flag
  - output: Good morning!
- `s5` [FAIL] missing required text '32'
  - output: 2^3 * 4 = 256
- `s6` [FAIL] ignored a short-answer request
  - output: Certainly! Here's an essay on rivers:  Rivers are natural waterways that play a crucial role in our planet’s ecosystem. They carry clean, fresh water from the mountains to the sea, providing life-giving resources for millions of people
- `s7` [ok] no automatic flag
  - output: 水在标准大气压下的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today?

## int4_rescue_mlp

- `s1` [ok] no automatic flag
  - output: Banana.
- `s2` [ok] no automatic flag
  - output: opposite
- `s3` [ok] no automatic flag
  - output: ```python def add_numbers(x, y):     """     Add two numbers together.          Parameters:     x (int): The first number to be added.     y (int): The second number to be added.      Returns
- `s4` [ok] no automatic flag
  - output: Good morning! In French it would be "Bonjour!"
- `s5` [ok] no automatic flag
  - output: 32
- `s6` [FAIL] ignored a short-answer request
  - output: Certainly! Here's an essay on rivers:  Rivers are natural wonders that stretch across continents, carrying with them the stories of human civilization and the forces of nature.  The journey of a river begins in the mountains or hillsides wh
- `s7` [ok] no automatic flag
  - output: 水的沸点是100摄氏度。
- `s8` [ok] no automatic flag
  - output: Hello! How can I assist you today? If you have any questions or need help with something specific, feel free to ask me that. I'm here to help you understand the world through natural language processing and machine learning techniques. What

