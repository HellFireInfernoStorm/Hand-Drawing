import enum

class Colors(enum.Enum):
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)
    BLUE = (0, 0, 255)
    YELLOW = (255, 255, 0)
    CYAN = (0, 255, 255)
    MAGENTA = (255, 0, 255)

    def addAlpha(self, alpha):
        return self.value + (alpha, )

    def prev(self):
        members = list(self.__class__)
        return members[(members.index(self) - 1) % len(members)]

    def next(self):
        members = list(self.__class__)
        return members[(members.index(self) + 1) % len(members)]
