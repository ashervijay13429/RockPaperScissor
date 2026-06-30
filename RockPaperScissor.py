from ultralytics import YOLO
import cv2
import random
import time




model = YOLO('RockPaperScissor.pt')

class RockPaperScissor:

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.player_score = 0
        self.ai_score = 0
        self.chose = ['paper', 'rock', 'scissor']
        self.name = ''

    def game(self):
        n = input('Shall We Start....[y/n]')

        if n == 'y':
            for i in range(1,6):
                print('Round ', i)
                time.sleep(1)
                print("Countdown: 1")
                time.sleep(1)
                print("Countdown: 2")
                time.sleep(1)
                print("Countdown: 3")
                self.option = random.choice(self.chose)
                self.ret, self.frame = self.cap.read()
                self.result = model(self.frame, device=0, verbose=False)

                for box in self.result[0].boxes:
                    self.cls = int(box.cls[0])
                    self.name = model.names[self.cls]
                
                if (self.name == 'paper' and self.option == 'rock') or (self.name == 'rock' and self.option == 'scissor') or (self.name == 'scissor' and self.option == 'paper'):
                    self.player_score += 1
                    print('Player scored :)')

                elif self.name == self.option:
                    print('Draw')

                else:
                    self.ai_score += 1
                    print('AI scored :(')
                
                time.sleep(3)
                
            if self.ai_score > self.player_score:
                print('+----------------+')
                print('|  Player |  AI  |')
                print('|----------------|')
                print('|   ', self.player_score, '   | ', self.ai_score, '  |')
                print('|         |      |')
                print('+----------------+')
                print('AI Wins....')

            elif self.ai_score < self.player_score:
                print('+----------------+')
                print('|  Player |  AI  |')
                print('|----------------|')
                print('|  ', self.player_score, '    | ', self.ai_score, '  |')
                print('|         |      |')
                print('+----------------+')
                print('Player wins!!!!!')

            else:
                print('+----------------+')
                print('|  Player |  AI  |')
                print('|----------------|')
                print('|  ', self.player_score, '    | ', self.ai_score, '  |')
                print('|         |      |')
                print('+----------------+')
                print('MATCH DRAW')

    def __del__(self):
        self.cap.release()
        cv2.destroyAllWindows()
                 
        


start = RockPaperScissor()
start.game()
del start