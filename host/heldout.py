"""Held-out single turns, written before open-vocabulary training. Do not train
on these or tune against individual rows. Fresh context, wanted action first.
Topics 6..11 follow the group order in dialogue.DOMAINS.
"""
HELD = {
 0: """1 hey friend
1 good evening to you
3 i keep making mistakes on this
3 i cannot figure this out
3 my brain is stuck on this assignment
12 thanks that was useful
12 i appreciate your patience
12 see you tomorrow
13 are you a robot
13 what kind of things can you talk about
14 i hate this so much
14 i am exhausted and upset
14 this makes me want to cry
15 i did not follow that
15 could you say that in a simpler way
6 my teacher gave us a worksheet about multiplication
6 i need to count the total amount
7 we are mixing chemicals in class
7 my chemistry project is due soon
8 i have finals next week
8 how should i prepare for my midterm
9 my software has an error
9 i am writing a game in python
10 the curve goes up and then down
10 the vertical axis confuses me
11 i have to write a paragraph about a novel
11 my introduction sounds boring""",
 1: """6 how do i find the hypotenuse
6 i forgot the formula for a cylinder
6 are these two lines parallel
7 where does the curve cross the vertical axis
7 what does steepness tell me about a line
7 i have to sketch y as x changes
8 when do i use cosine instead of sine
8 how do i convert an angle to radians
8 the unit circle makes no sense
9 what are the odds of rolling two dice
9 the average seems too high
9 how do outliers affect a survey
10 how much is the discount on a shirt
10 i need to scale a recipe
10 how do i write a decimal as a fraction
11 how do i expand these brackets
11 the exponent is negative
11 can this quadratic expression be factored""",
 2: """6 why do objects fall at the same rate
6 how does a magnet push another magnet
6 what makes a rocket go up
7 why does iron rust
7 what holds a molecule together
7 how strong is this acid
8 what happens inside mitochondria
8 how do plants make food
8 why do children look like their parents
9 what causes hurricanes
9 how do volcanoes form
9 why does the moon change shape
10 my measurements are not consistent
10 how many trials should we run
10 what is a control group
11 why does ice float
11 what happens when a gas is heated
11 how is a liquid different from a solid""",
 3: """6 what does the carry flag do
6 can i use iy in my routine
6 my accumulator gets overwritten
7 how do i pass parameters to a subroutine
7 my program crashes when it returns
7 do i need to save registers before calling
8 my program freezes when i write to vram
8 how do i read a byte from an array
8 how can i clear a buffer
9 how do i repeat something ten times
9 my counter never reaches zero
9 when should i use a conditional jump
10 my drawing routine is too slow
10 how many clock cycles does this take
10 can i make this faster by unrolling
11 how do i assemble my first program
11 where do i put a breakpoint
11 my source file will not compile""",
 4: """6 how do i know who made this game
6 the hash does not match the website
6 is this download official
7 a friend sent me a weird game
7 could this program be infected
7 is it dangerous to run this
8 my programs vanished from the archive
8 a variable i never created appeared
8 something altered my saved data
9 how do i recover my lost programs
9 i want to save a copy of everything
9 what should i do after an attack
10 is it safe to plug into a strange computer
10 someone sent a file over the cable
10 can another calculator send me things
11 my calculator keeps restarting
11 how do i watch what a program does
11 how can i protect my calculator""",
 5: """6 am i allowed to test my friends calculator
6 do i need consent before i begin
6 what is off limits for this assessment
7 where could an attacker get in
7 which files does the program accept from strangers
7 what can i send over the link port
8 how do i figure out what this binary does
8 i am reading the machine code of a routine
8 which system calls does it make
9 a long string makes the program crash
9 how do i find bugs with random input
9 the name field has no length check
10 how do i set up a safe place to experiment
10 should i try this on real hardware
10 i want to reset the emulator after each run
11 how should i tell the developer about a flaw
11 how serious is this problem
11 what belongs in my writeup""",
}


def held(domain):
    for line in HELD[domain].splitlines():
        action, text = line.split(" ", 1)
        yield int(action), text
