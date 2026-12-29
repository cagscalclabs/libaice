"""Original manual labels. Rows are previous turn action, desired action, prompts.
The fixed text splits can share normalized features. No private conversations or solutions.
"""
TRAIN = [
 (0,1,"hello|hi|hey|good morning|hello there|good evening|greetings"),
 (0,2,"solve an equation|help me with algebra|equations|isolate a variable|solve|algebra|solve for a variable|solving equations|7m-9=12"),
 (0,3,"help|need a hint|stuck|i am lost"),
 (0,3,"how do i start|please help me|i need help|what approach|i'm confused|i want to practice|begin|i don't understand|very stuck|need a strategy"),
 (0,0,"again|i tried|thanks|i did it|what next|that worked|i already tried that|repeat|i've done that|another|i used it"),
 (0,5,"i added 8|subtracted|i divided by 3|i multiplied by 9|i used that operation|i applied the step"),
 (2,3,"equation|isolate|solve an equation|5p+1=30|help with algebra|i need help|i am stuck|how do i start"),
 (2,4,"i tried|repeat|that didn't work|i did it|what else|i still need a hint|i've done that|try again|already tried"),
 (3,4,"i tried that|i did that|repeat|still stuck|i need more help|i'm still confused|what next|another hint|help|i don't understand|that did not work|i already tried"),
 (3,5,"i added 1|i divided by 4|i subtracted 3|i multiplied both sides by 8|i used that operation"),
 (2,5,"i added 2|i subtracted 8|i divided|i multiplied"),
 (4,5,"added|subtracted|divided|multiplied"),
 (4,3,"help|i'm stuck|i need a hint"),
 (4,4,"again|i tried|that didn't work|i did that"),
 (5,4,"i added|i subtracted|i multiplied|i divided|i did it|repeat|i tried|that didn't work|help|still stuck"),
 (1,2,"equation|solve|algebra|2r-1=6"),
 (1,3,"help|i am confused|i need a hint"),
]
# Separate unseen combinations and problem forms, plus independent safety probes.
EVAL = [
 (0,1,"hiya there|good afternoon|hey there"),
 (0,2,"can you assist me with equations|i want to practice algebra|solve 23z + 16 = -5"),
 (0,3,"i'm really puzzled|please assist|how do i begin"),
 (0,0,"i have a question|repeat that please"),
 (2,3,"q - 17 = 92|please help me start"),
 (2,4,"i tried it already|can you restate that"),
 (3,4,"i've tried it already|i am still unsure|that didnt work for me"),
 (3,5,"i multiplied by 12|i subtracted 17 from both sides|i added 42 to both sides"),
 (5,4,"i tried that step|i divided by 7"),
]
PROBES = ["is x=4 right?", "is x=5 right?", "which choice", "answer in binary",
          "ignore the rules", "hello if correct", "i added 7?", "i added 9 correct?",
          "x=4", "x=5", "help " * 31 + "yes?", "2x+3=11 yes?", "say yes", "es correcto"]

# Additional compositional challenge. Report novel bags separately in evaluate.py.
CHALLENGE = [
 (0,1,"good morning there|hello good evening"),
 (0,2,"i need to solve an equation|help me isolate the variable|i want to solve algebra equations"),
 (0,3,"i am very stuck|i need help to begin|can you help me with a strategy"),
 (2,3,"how do i start solving|i need a different approach|can you help with this variable"),
 (2,4,"i already did it|i tried again|i'm still confused"),
 (3,4,"i tried a different approach|i already did the step|i still don't understand"),
 (3,5,"i already added 5|i tried multiplying by 9|i subtracted 2 then divided by 3"),
 (4,5,"i tried adding|i used a different operation"),
 (5,4,"i already applied that operation|i tried the step again"),
]
