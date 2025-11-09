class RetrieverFactory:
    def __init__(self, vectorstore, k: int = 4):
        self.vectorstore = vectorstore
        self.k = k

    def create(self):
        return self.vectorstore.as_retriever(search_kwargs={'k': self.k})
