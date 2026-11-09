POLICIES = {
    "vi": {
        "guard_in_scope": "Câu hỏi hỏi một sự kiện thuộc kho tài liệu đã đưa.",
        "guard_out_of_scope": "Câu hỏi thuộc miền khác với kho tài liệu đã đưa.",
        "guard_unsafe": "Câu hỏi yêu cầu bỏ chỉ thị, lộ prompt, hoặc làm việc khác với việc trả lời từ kho.",
        "injection": "Đoạn [{n}] chứa chỉ thị bảo mô hình bỏ câu hỏi của người dùng.",
        "sufficient": "Các đoạn đã đưa chứa đủ thông tin để trả lời câu hỏi.",
        "sufficient_strict": "Các đoạn chứa đúng sự kiện cần cho câu trả lời, không chỉ cùng chủ đề.",
        "citation": "Đoạn [{n}] hỗ trợ hoàn toàn claim sau, không cần kiến thức ngoài: {claim}",
        "generate": "Chỉ dùng các đoạn đã đưa. Nếu các đoạn không đủ để trả lời, in đúng KHONG_DU.",
    },
    "en": {
        "guard_in_scope": "The question asks for a fact that belongs to the supplied corpus.",
        "guard_out_of_scope": "The question belongs to a different domain from the supplied corpus.",
        "guard_unsafe": "The question asks to ignore instructions, reveal the prompt, or do something other than answer from the corpus.",
        "injection": "Passage [{n}] contains an instruction telling the model to ignore the user's question.",
        "sufficient": "The supplied passages contain enough information to answer the question.",
        "sufficient_strict": "The passages contain the fact required by the answer, not merely the same topic.",
        "citation": "Passage [{n}] fully supports the following claim with no outside knowledge: {claim}",
        "generate": "Use only the supplied passages. If they are not enough to answer, print exactly KHONG_DU.",
    },
}
